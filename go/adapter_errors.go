package llmclient

import (
	"maps"
	"net/http"
	"strings"
)

// Errors as the vendors state them (spec §7): the errors of OpenAI's dialect, and the error object of any kind
// after a 2xx head.

// noErrorMessage is the text of an error object that has no message.
const noErrorMessage = "upstream stream error"

// refuseUpstreamError refuses an answer, a page of a list or an event of a stream whose top-level error is an
// object: the call fails with the error that object is, by the operation's own classify.
func refuseUpstreamError(kind ProviderKind, answer map[string]any, classify classifier) error {
	if stated, ok := jsonMap(answer, "error"); ok {
		return errorAfterHead(kind, stated, classify)
	}
	return nil
}

// errorAfterHead is the error of an error object after a 2xx head: that of an answer with this body and the
// status the object gives or is read by, without a delay hint.
func errorAfterHead(kind ProviderKind, stated map[string]any, classify classifier) *LlmProviderError {
	_, hasMessage := jsonString(stated, "message")
	if !hasMessage {
		if stated = maps.Clone(stated); stated == nil {
			stated = map[string]any{}
		}
		stated["message"] = noErrorMessage
	}
	status, known := namedStatus(kind, stated)
	// Any other number counts as absent.
	if code, ok := jsonUint64(stated, "code"); ok && code >= 400 && code <= 599 {
		status, known = int(code), true
	}
	body, _ := marshalJSONNoEscape(map[string]any{"error": stated})
	err := classify(errorResponse{status: status, body: body, kind: kind, afterHead: true})
	if err.Kind == ErrKindRateLimited && !hasMessage {
		// The provider sent no text.
		err.Message = ""
	}
	if !known {
		// The provider stated no status (spec §2.6).
		err.Status = 0
	}
	return err
}

// namedStatus is the status that the code or the type of an error object names, and true; or the one by whose rules the
// object is read, and false (spec §7).
func namedStatus(kind ProviderKind, stated map[string]any) (status int, known bool) {
	code, _ := jsonString(stated, "code")
	errType, _ := jsonString(stated, "type")
	switch kind {
	case ProviderKindOpenAI, ProviderKindOpenAICompatible, ProviderKindOpenRouter:
		message, _ := jsonString(stated, "message")
		switch {
		case isOpenAIContextOverflow(code, errType, message):
			return http.StatusBadRequest, false
		case code == "rate_limit_exceeded" || code == "slow_down" || code == "flex_unavailable" ||
			errType == "rate_limit_error":
			return http.StatusTooManyRequests, true
		case code == "server_is_overloaded" || errType == "service_unavailable_error":
			return http.StatusServiceUnavailable, true
		case isServerFailure(code, errType):
			return http.StatusInternalServerError, false
		}
	case ProviderKindAnthropic:
		// The status that Anthropic documents for an error type, but for invalid_request_error, which it uses
		// for several.
		switch errType {
		case "authentication_error":
			return http.StatusUnauthorized, true
		case "billing_error":
			return http.StatusPaymentRequired, true
		case "permission_error":
			return http.StatusForbidden, true
		case "not_found_error":
			return http.StatusNotFound, true
		case "conflict_error":
			return http.StatusConflict, true
		case "request_too_large":
			return http.StatusRequestEntityTooLarge, true
		case "rate_limit_error":
			return http.StatusTooManyRequests, true
		case "overloaded_error":
			return 529, true
		case "api_error":
			return http.StatusInternalServerError, true
		case "timeout_error":
			// Anthropic sends it with several statuses.
			return http.StatusGatewayTimeout, false
		}
	case ProviderKindGemini, ProviderKindSystemOne:
	}
	return http.StatusBadRequest, false
}

// isServerFailure reports whether an error object of OpenAI's dialect names a failure of the server that has no
// documented status (spec §7).
func isServerFailure(code, errType string) bool {
	return code == "overloaded" || code == "server_error" ||
		errType == "overloaded_error" || errType == "server_error" || errType == "api_error"
}

// isOpenAIContextOverflow is the context-overflow rule of OpenAI's dialect (spec §7), for an error body and a
// stream's error event. BadRequestError is vLLM's type for every 400 and invalid_request_error older llama.cpp's,
// so there the message decides.
func isOpenAIContextOverflow(code, errType, message string) bool {
	if code == "context_length_exceeded" || errType == "exceed_context_size_error" {
		return true
	}
	if code != "" || (errType != "" && errType != "BadRequestError" && errType != "invalid_request_error") {
		return false
	}
	lower := strings.ToLower(message)
	return strings.Contains(lower, "exceeds the available context size") ||
		strings.Contains(lower, "maximum context length") ||
		strings.Contains(lower, "maximum model length") ||
		strings.Contains(lower, "longer than the model's context length") ||
		strings.Contains(lower, "context window") ||
		strings.Contains(lower, "n_ctx")
}

// isRefusedPromptCode reports whether an error.code of OpenAI's dialect says the content policy refused the prompt.
func isRefusedPromptCode(code string) bool {
	switch code {
	case "moderation_blocked", "content_policy_violation", "image_content_policy_violation", "contentFilter",
		"content_filter":
		return true
	}
	return false
}

// classifyOpenAIDialect is the error of an answer in OpenAI's dialect, on every kind and in every operation of it.
func classifyOpenAIDialect(r errorResponse, model string) *LlmProviderError {
	raw := string(r.body)
	answer, err := decodeJSONMap(r.body)
	if err != nil {
		// A body that is not a JSON object has no error message to match (spec §7).
		return classifyGenericStatus(r, raw)
	}
	stated, _ := jsonMap(answer, "error")
	isOpenRouter := r.kind == ProviderKindOpenRouter
	if isOpenRouter {
		stated = withProviderMessage(stated)
	}
	code, _ := jsonString(stated, "code")
	errType, _ := jsonString(stated, "type")
	message, ok := jsonString(stated, "message")
	if !ok {
		message = raw
	}
	text := message
	if code != "" {
		text = code + ": " + message
	}
	if isOpenRouter {
		if err := classifyOpenRouterError(r, stated, model, text); err != nil {
			return err
		}
	}
	if r.status == http.StatusBadRequest && isOpenAIContextOverflow(code, errType, message) {
		return NewContextExceededError(model)
	}
	// The body of a refused redirect says nothing about the call.
	aboutCall := r.status >= 400
	if aboutCall && isRefusedPromptCode(code) {
		return NewFilteredError(SafetyCategorySafety{})
	}
	if aboutCall && !isOpenRouter && isOpenAIQuotaCode(code) {
		return r.rateLimited(RateLimitReasonQuota, text)
	}
	generic := classifyGenericStatus(r, text)
	if r.afterHead && code == "" && errType != "" && generic.Kind == ErrKindTransient {
		// Without a code the text of an error after a 2xx head names the type (spec §2.6).
		return classifyGenericStatus(r, errType+": "+message)
	}
	return generic
}

// refuseOpenAIDialectError refuses an answer, an event or a choice in OpenAI's dialect that carries an error object.
func refuseOpenAIDialectError(kind ProviderKind, answer map[string]any, model string) error {
	return refuseUpstreamError(kind, answer, func(r errorResponse) *LlmProviderError {
		return classifyOpenAIDialect(r, model)
	})
}

// classifyOpenRouterError is what only OpenRouter says, in the metadata of its error object, or nil; text is the
// error's text.
func classifyOpenRouterError(r errorResponse, stated map[string]any, model, text string) *LlmProviderError {
	metadata, _ := jsonMap(stated, "metadata")
	errorType, _ := jsonString(metadata, "error_type")
	if errorType == "context_length_exceeded" {
		return NewContextExceededError(model)
	}
	switch r.status {
	case http.StatusPaymentRequired:
		if source, _ := jsonString(metadata, "limit_source"); source == "openrouter_in_flight_budget" {
			// The account's other calls hold its budget for now: the credit is not spent (spec §6.2.4).
			return r.rateLimited(RateLimitReasonRate, text)
		}
	case http.StatusForbidden:
		if metadata["reasons"] != nil || errorType == "content_policy_violation" || errorType == "refusal" {
			return NewFilteredError(SafetyCategorySafety{})
		}
	}
	return nil
}

// withProviderMessage is OpenRouter's error object with the provider's own message after its own (spec §7,
// Provider errors), or the object as it came when it states none.
func withProviderMessage(stated map[string]any) map[string]any {
	metadata, _ := jsonMap(stated, "metadata")
	message, hasMessage := jsonString(stated, "message")
	raw, hasRaw := jsonString(metadata, "raw")
	if !hasMessage || !hasRaw {
		return stated
	}
	text := raw
	if payload, err := decodeJSONMap([]byte(raw)); err == nil {
		inner, _ := jsonMap(payload, "error")
		if nested, ok := jsonString(inner, "message"); ok {
			text = nested
		} else if top, ok := jsonString(payload, "message"); ok {
			text = top
		}
	}
	named := maps.Clone(stated)
	named["message"] = message + ": " + text
	return named
}

// openRouterErrorMessage is the message of an OpenRouter error body: error.message with the provider's text
// after it, or the body's own text when it has no error.message string.
func openRouterErrorMessage(body []byte) string {
	answer, _ := decodeJSONMap(body)
	stated, _ := jsonMap(answer, "error")
	if message, ok := jsonString(withProviderMessage(stated), "message"); ok {
		return message
	}
	return string(body)
}
