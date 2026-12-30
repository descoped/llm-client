package llmclient

import (
	"context"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"net"
	"net/http"
	"net/http/httptrace"
	"net/url"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// headerContentType is the Content-Type header of a request body or an answer (RFC 9110, section 8.3).
const headerContentType = "Content-Type"

// maxErrorBodyBytes caps error response body reads (1 MiB) so oversized error bodies never exhaust memory.
const maxErrorBodyBytes = 1_048_576

// maxResponseBodyBytes caps a unary response body (32 MiB, spec §6.1); a larger one fails closed as parse.
const maxResponseBodyBytes = 33_554_432

// maxDataResponseBodyBytes caps the answer of an Embed call, whose content is data (spec §6.1): the vectors
// of one full OpenAI call are 118 MiB as JSON numbers.
const maxDataResponseBodyBytes = 268_435_456

// parseUnsignedOWS parses an unsigned decimal integer trimmed of ASCII space and tab only (RFC 9110 OWS,
// never Unicode whitespace); one beyond 64 bits saturates.
func parseUnsignedOWS(value string) (uint64, bool) {
	trimmed := strings.Trim(value, " \t")
	if trimmed == "" || !isASCIIDigits(trimmed) {
		return 0, false
	}
	n, err := strconv.ParseUint(trimmed, 10, 64)
	if err != nil {
		// All digits, so the only failure is overflow.
		return math.MaxUint64, true
	}
	return n, true
}

// saturatingDuration is n units as a time.Duration, saturating at the largest Duration.
func saturatingDuration(n uint64, unit time.Duration) time.Duration {
	if n > math.MaxInt64 {
		return time.Duration(math.MaxInt64)
	}
	signed := int64(n)
	if signed > math.MaxInt64/int64(unit) {
		return time.Duration(math.MaxInt64)
	}
	return time.Duration(signed) * unit
}

// ParseDelayHint reads the delay hint of a non-2xx response (spec §6.2.4), uncapped and in whole
// milliseconds: a valid retry-after-ms wins over Retry-After (delta-seconds or an RFC 9110 HTTP-date; a
// date in the past is a 0 ms hint). Anything else is no hint (ok false). A hint beyond the largest
// time.Duration saturates.
func ParseDelayHint(headers http.Header, now time.Time) (time.Duration, bool) {
	if raw := headers.Values("Retry-After-Ms"); len(raw) > 0 {
		if ms, ok := parseUnsignedOWS(raw[0]); ok {
			return saturatingDuration(ms, time.Millisecond), true
		}
	}
	raw := headers.Values("Retry-After")
	if len(raw) == 0 {
		return 0, false
	}
	if secs, ok := parseUnsignedOWS(raw[0]); ok {
		return saturatingDuration(secs, time.Second), true
	}
	target, ok := parseHTTPDate(strings.Trim(raw[0], " \t"), now)
	if !ok {
		return 0, false
	}
	delta := target.Sub(now)
	if delta < 0 {
		delta = 0
	}
	return delta.Truncate(time.Millisecond), true
}

// httpDateForms are the three forms of an RFC 9110 HTTP-date (section 5.6.7): IMF-fixdate, RFC 850 and asctime.
// http.ParseTime reads names in any case and fractions of a second, which are not HTTP-dates.
var httpDateForms = []*regexp.Regexp{
	regexp.MustCompile(`^(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun), (?P<day>\d{2}) (?P<month>[A-Z][a-z]{2}) (?P<year>\d{4}) ` +
		`(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2}) GMT$`),
	regexp.MustCompile(`^(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day, (?P<day>\d{2})-(?P<month>[A-Z][a-z]{2})-` +
		`(?P<year>\d{2}) (?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2}) GMT$`),
	regexp.MustCompile(`^(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) (?P<month>[A-Z][a-z]{2}) (?P<day>[ \d]\d) ` +
		`(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2}) (?P<year>\d{4})$`),
}

var httpDateMonths = []string{"Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"}

// parseHTTPDate reads an HTTP-date. The day name is not compared with the date (spec §6.2.4).
func parseHTTPDate(value string, now time.Time) (time.Time, bool) {
	for _, form := range httpDateForms {
		match := form.FindStringSubmatch(value)
		if match == nil {
			continue
		}
		number := func(name string) int {
			// The form matched, so the field is digits, and a space before a one-digit day.
			n, _ := strconv.Atoi(strings.TrimSpace(match[form.SubexpIndex(name)]))
			return n
		}
		year, day, hour, minute, second := number("year"), number("day"), number("hour"), number("minute"), number("second")
		month := time.Month(slices.Index(httpDateMonths, match[form.SubexpIndex("month")]) + 1)
		if len(match[form.SubexpIndex("year")]) == 2 {
			latest := now.UTC().Year() + 50
			year = latest - (latest-year)%100
		}
		// Day 0 of the next month is the last day of this one.
		monthDays := time.Date(year, month+1, 0, 0, 0, 0, 0, time.UTC).Day()
		if month == 0 || year < 1900 || day < 1 || day > monthDays || hour > 23 || minute > 59 || second > 60 {
			return time.Time{}, false
		}
		return time.Date(year, month, day, hour, minute, second, 0, time.UTC), true
	}
	return time.Time{}, false
}

// isOpenAIQuotaCode reports whether an OpenAI-family error.code says the account's credit, spend or
// billing limit is reached (spec §6.2.4).
func isOpenAIQuotaCode(code string) bool {
	switch code {
	case "insufficient_quota", "billing_not_active", "credit_balance_exhausted",
		"project_spend_limit_exceeded", "organization_spend_limit_exceeded",
		"api_key_spend_limit_exceeded", "organization_usage_limit_exceeded":
		return true
	}
	return false
}

// quotaOrRate is the reason of a vendor's rate limit.
func quotaOrRate(quota bool) RateLimitReason {
	if quota {
		return RateLimitReasonQuota
	}
	return RateLimitReasonRate
}

// RateLimitReasonFor reads the reason of a 429 from its error body (spec §6.2.4): quota when the body
// says the account's credit, spend or billing limit is reached, else rate. A body that is not JSON, or
// lacks the vendor's field, gives rate.
func RateLimitReasonFor(kind ProviderKind, body []byte) RateLimitReason {
	quota := false
	switch kind {
	case ProviderKindOpenAI, ProviderKindOpenAICompatible:
		if val, err := decodeJSONMap(body); err == nil {
			errObj, _ := jsonMap(val, "error")
			code, _ := jsonString(errObj, "code")
			quota = isOpenAIQuotaCode(code)
		}
	case ProviderKindAnthropic:
		if val, err := decodeJSONMap(body); err == nil {
			errObj, _ := jsonMap(val, "error")
			details, _ := jsonMap(errObj, "details")
			code, _ := jsonString(details, "error_code")
			quota = code == "enforced_spend_limit_reached"
		}
	case ProviderKindGemini:
		if val, err := decodeJSONMap(body); err == nil {
			quota = geminiQuota(val)
		}
	case ProviderKindOpenRouter, ProviderKindSystemOne:
	}
	return quotaOrRate(quota)
}

const (
	geminiQuotaFailureType = "type.googleapis.com/google.rpc.QuotaFailure"
	geminiRetryInfoType    = "type.googleapis.com/google.rpc.RetryInfo"
	// The limit_source values of an OpenRouter 429 whose limit resets at the next full minute.
	openRouterFreeModelLimit  = "openrouter_free_tier_per_minute"
	openRouterNewAccountLimit = "openrouter_new_account"
	// maxProtoDurationSeconds is the largest protobuf Duration, in seconds.
	maxProtoDurationSeconds = 315_576_000_000
)

// googleDetails returns the entries of a Google error body's error.details[] whose @type is typeURL,
// in order.
func googleDetails(body map[string]any, typeURL string) []map[string]any {
	errObj, _ := jsonMap(body, "error")
	details, _ := jsonSlice(errObj, "details")
	var out []map[string]any
	for _, raw := range details {
		d, ok := raw.(map[string]any)
		if !ok {
			continue
		}
		if t, ok := jsonString(d, "@type"); ok && t == typeURL {
			out = append(out, d)
		}
	}
	return out
}

// geminiQuota reports whether a Gemini 429 is a quota (spec §6.2.4): a QuotaFailure violation names
// the daily quota (a quotaId containing PerDay) or a quota of "0" for the model on the caller's tier.
// The message text is never matched.
func geminiQuota(body map[string]any) bool {
	for _, d := range googleDetails(body, geminiQuotaFailureType) {
		violations, _ := jsonSlice(d, "violations")
		for _, raw := range violations {
			v, ok := raw.(map[string]any)
			if !ok {
				continue
			}
			if id, ok := jsonString(v, "quotaId"); ok && strings.Contains(id, "PerDay") {
				return true
			}
			if value, ok := jsonString(v, "quotaValue"); ok && value == "0" {
				return true
			}
		}
	}
	return false
}

// BodyDelayHint reads the delay hint a 429's body gives when its headers give none (spec §6.2.4), in
// whole milliseconds: a Gemini RetryInfo.retryDelay on a rate limit, rounded up, or the time from now
// until a per-minute limit of OpenRouter resets. Everything else gives no hint (ok false). The hint is in
// milliseconds because the protobuf range (about 10,000 years) exceeds a time.Duration.
func BodyDelayHint(kind ProviderKind, body []byte, now time.Time) (millis int64, ok bool) {
	switch kind {
	case ProviderKindGemini:
		return geminiDelayHint(body)
	case ProviderKindOpenRouter:
		return openRouterDelayHint(body, now)
	case ProviderKindOpenAI, ProviderKindOpenAICompatible, ProviderKindAnthropic, ProviderKindSystemOne:
		return 0, false
	}
	return 0, false
}

// geminiDelayHint is the RetryInfo.retryDelay of a rate limit; a quota gives none.
func geminiDelayHint(body []byte) (millis int64, ok bool) {
	val, err := decodeJSONMap(body)
	if err != nil || geminiQuota(val) {
		return 0, false
	}
	infos := googleDetails(val, geminiRetryInfoType)
	if len(infos) == 0 {
		return 0, false
	}
	delay, ok := jsonString(infos[0], "retryDelay")
	if !ok {
		return 0, false
	}
	return parseProtoDuration(delay)
}

// openRouterDelayHint is the time from now until a per-minute limit resets, which X-RateLimit-Reset states in
// milliseconds since the epoch.
func openRouterDelayHint(body []byte, now time.Time) (millis int64, ok bool) {
	val, err := decodeJSONMap(body)
	if err != nil {
		return 0, false
	}
	errObj, _ := jsonMap(val, "error")
	metadata, _ := jsonMap(errObj, "metadata")
	if source, _ := jsonString(metadata, "limit_source"); source != openRouterFreeModelLimit && source != openRouterNewAccountLimit {
		return 0, false
	}
	headers, _ := jsonMap(metadata, "headers")
	text, _ := jsonString(headers, "X-RateLimit-Reset")
	reset, valid := parseUnsignedOWS(text)
	if nowMs := uint64(now.UnixMilli()); valid && reset > nowMs {
		return int64(min(reset-nowMs, math.MaxInt64)), true
	}
	return 0, false
}

// parseProtoDuration reads a protobuf JSON duration ("39s", "39.844676573s"): whole seconds in ASCII
// digits, an optional "." and one to nine digits, then "s"; at most the protobuf range. It is rounded up
// to whole milliseconds.
func parseProtoDuration(text string) (int64, bool) {
	number, found := strings.CutSuffix(text, "s")
	if !found {
		return 0, false
	}
	whole, fraction, hasFraction := strings.Cut(number, ".")
	if whole == "" || !isASCIIDigits(whole) {
		return 0, false
	}
	seconds, err := strconv.ParseInt(whole, 10, 64)
	if err != nil || seconds > maxProtoDurationSeconds {
		return 0, false
	}
	var nanos int64
	if hasFraction {
		if len(fraction) < 1 || len(fraction) > 9 || !isASCIIDigits(fraction) {
			return 0, false
		}
		nanos, err = strconv.ParseInt(fraction+strings.Repeat("0", 9-len(fraction)), 10, 64)
		if err != nil {
			return 0, false
		}
	}
	const nanosPerMilli = 1_000_000
	return seconds*1000 + (nanos+nanosPerMilli-1)/nanosPerMilli, true
}

func isASCIIDigits(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

// CaptureSafeHeaders extracts only the safe diagnostic header allowlist (spec §6.3).
// A header sent more than once is reported once, its values joined with ", " in the order
// received. A value with any character outside 0x20..0x7E and HTAB renders as "<non-ascii>".
// All secret headers are omitted completely.
func CaptureSafeHeaders(headers http.Header) map[string]string {
	grouped := make(map[string][]string)
	for _, name := range slices.Sorted(maps.Keys(headers)) {
		lower := strings.ToLower(name)
		allowed := lower == "retry-after" ||
			lower == "retry-after-ms" ||
			lower == "request-id" ||
			lower == "anthropic-request-id" ||
			lower == "x-request-id" ||
			lower == "x-typesafe-request-id" ||
			strings.HasPrefix(lower, "x-ratelimit") ||
			strings.HasPrefix(lower, "anthropic-ratelimit")
		if allowed && len(headers[name]) > 0 {
			grouped[lower] = append(grouped[lower], headers[name]...)
		}
	}
	safe := make(map[string]string, len(grouped))
	for lower, values := range grouped {
		joined := strings.Join(values, ", ")
		if !isSafeASCIIHeaderValue(joined) {
			joined = "<non-ascii>"
		}
		safe[lower] = joined
	}
	return safe
}

func isSafeASCIIHeaderValue(s string) bool {
	for i := 0; i < len(s); i++ {
		b := s[i]
		if (b < 0x20 && b != '\t') || b >= 0x7f {
			return false
		}
	}
	return true
}

// isContentEncoded reports whether a response names a content coding other than identity. The body of such a
// response is never read: identity was requested, and a small compressed body can hold any amount of data
// (spec §6.1).
func isContentEncoded(headers http.Header) bool {
	for _, value := range headers.Values("Content-Encoding") {
		for coding := range strings.SplitSeq(value, ",") {
			if coding = strings.Trim(coding, " \t"); coding != "" && !strings.EqualFold(coding, "identity") {
				return true
			}
		}
	}
	return false
}

// asProviderError is err as the call's typed error; anything else is an internal error.
func asProviderError(err error) *LlmProviderError {
	var pe *LlmProviderError
	if errors.As(err, &pe) {
		return pe
	}
	return NewInternalError(err.Error())
}

type httpEgress struct {
	// transport sends one request. An http.Client over it would read the address of a redirect, which is never
	// followed (spec §6.1), and fail the call when it cannot.
	transport *http.Transport
	options   ClientOptions
	provider  string // the profile id
	kind      ProviderKind
	// redacted is the text that replaces the provider's secret in an error, empty for a provider without one.
	redacted string
	// closing is done once the provider is closed: nothing is sent from then on (spec §1.7).
	closing    context.Context
	beginClose context.CancelFunc
	mu         sync.Mutex
	// running counts the calls and streams that have begun and not ended; the client is theirs until the last ends.
	running int
	// secret is the provider's own secret as the calls keep it out of their errors, nil once closed.
	secret *secretBytes
}

// proxyUnlessPlainHTTP sends a plain http:// request, which can only reach a loopback host
// (spec §2.3), direct; it never goes through a proxy, whatever HTTP_PROXY, ALL_PROXY or NO_PROXY
// say (spec §6.1). https:// requests keep http.ProxyFromEnvironment.
func proxyUnlessPlainHTTP(r *http.Request) (*url.URL, error) {
	if r.URL.Scheme == "http" {
		return nil, nil
	}
	return http.ProxyFromEnvironment(r)
}

// newTransport is the HTTP transport of one provider: no provider shares a connection with another.
func newTransport(options ClientOptions, profile *ProviderProfile) (*http.Transport, error) {
	tlsConfig, err := options.tlsConfig(profile)
	if err != nil {
		return nil, err
	}
	// connecting ends the attempt at ConnectTimeout. These two end what net/http still does then: it goes on opening
	// the connection of a cancelled request.
	connectTimeout := options.withDefaults().ConnectTimeout
	dialer := &net.Dialer{
		Timeout:   connectTimeout,
		KeepAlive: 30 * time.Second,
	}
	return &http.Transport{
		Proxy:                 proxyUnlessPlainHTTP,
		DialContext:           dialer.DialContext,
		TLSClientConfig:       tlsConfig,
		ForceAttemptHTTP2:     true,
		MaxIdleConns:          100,
		IdleConnTimeout:       90 * time.Second,
		TLSHandshakeTimeout:   connectTimeout,
		ExpectContinueTimeout: 1 * time.Second,
	}, nil
}

// newHTTPEgress is the egress of one provider's profile over transport: the retry policy and limiter are told its id
// and kind. The secret of cred, nil for a provider without one, is kept out of every error.
func newHTTPEgress(options ClientOptions, profile *ProviderProfile, cred *ProviderCredential, transport *http.Transport) *httpEgress {
	opts := options.withDefaults()
	// transport has read both; no copy of the key stays here (spec §6.6).
	opts.TrustAnchorsPEM, opts.ClientIdentity = nil, nil
	redacted := ""
	if cred != nil {
		redacted = cred.RedactedString()
	}
	closing, beginClose := context.WithCancel(context.Background())
	return &httpEgress{
		closing:    closing,
		beginClose: beginClose,
		transport:  transport,
		options:    opts,
		provider:   profile.ID(),
		kind:       profile.Kind(),
		redacted:   redacted,
		secret:     newSecretBytes(cred.exposeSecret()),
	}
}

func (e *httpEgress) Options() ClientOptions {
	return e.options
}

// Close wipes the egress's copy of the secret and closes idle connections. Nothing is sent from now on: a call that
// waits to send ends as closed, and one already sent runs on, with its own copy of the secret (spec §1.7).
func (e *httpEgress) Close() {
	if e == nil {
		return
	}
	e.beginClose()
	e.mu.Lock()
	if e.secret != nil {
		clear(e.secret.b)
		e.secret = nil
	}
	e.mu.Unlock()
	if e.transport != nil {
		e.transport.CloseIdleConnections()
	}
}

// ended is why a call may send nothing more: the caller has cancelled it, which wins, or the provider is closed.
func (e *httpEgress) ended(ctx context.Context) *LlmProviderError {
	switch {
	case ctx.Err() != nil:
		return NewCancelledError()
	case e.closing.Err() != nil:
		return NewConfigurationError(errProviderClosed)
	}
	return nil
}

// begin starts call: it copies the secrets the call sends and counts it as running until the end it returns, called
// once, wipes them.
func (e *httpEgress) begin(ctx context.Context, call *callSpec) (*sentSecrets, func(), *LlmProviderError) {
	if err := e.ended(ctx); err != nil {
		return nil, nil, err
	}
	secrets, err := e.secretsOf(call)
	if err != nil {
		return nil, nil, err
	}
	e.mu.Lock()
	e.running++
	e.mu.Unlock()
	return secrets, func() {
		secrets.wipe()
		e.mu.Lock()
		e.running--
		last := e.running == 0 && e.closing.Err() != nil
		e.mu.Unlock()
		if last {
			// The connections this call and others used when the provider was closed. net/http takes a cancelled
			// HTTP/2 stream off its connection in the background, so that one may be idle only a moment later.
			e.transport.CloseIdleConnections()
			time.AfterFunc(time.Second, e.transport.CloseIdleConnections)
		}
	}, nil
}

// secretsOf copies the secrets call sends, for the caller to wipe when the call ends. A provider whose secret is
// gone fails as closed: nothing is sent that could not be kept out of an error. An MCP credential closed by now
// has nothing to copy, and fails when the body is encoded.
func (e *httpEgress) secretsOf(call *callSpec) (*sentSecrets, *LlmProviderError) {
	var secrets []sentSecret
	if e.redacted != "" {
		e.mu.Lock()
		if e.secret == nil {
			e.mu.Unlock()
			return nil, NewConfigurationError(errProviderClosed)
		}
		own := newSecretBytes(slices.Clone(e.secret.b))
		e.mu.Unlock()
		secrets = append(secrets, sentSecret{secret: own, redacted: e.redacted})
	}
	for _, credential := range call.mcpTokens {
		if token := newSecretBytes(credential.exposeSecret()); token != nil {
			secrets = append(secrets, sentSecret{secret: token, redacted: credential.RedactedString()})
		}
	}
	return newSentSecrets(secrets), nil
}

type reqBuilder func(ctx context.Context) (*http.Request, error)

// usageReader reads the usage in the JSON object of a 2xx answer, as an event and a limiter get it; nil when it states
// none.
type usageReader func(answer map[string]any) *TokenUsage

// callSpec is the call an egress request belongs to: what the retry policy and the limiter are told.
type callSpec struct {
	operation Operation
	model     string
	started   time.Time
	// readUsage reads the usage of a unary answer that failed (spec §6.5); nil for a call whose answers state none, and
	// for a stream.
	readUsage usageReader
	// mcpTokens are the credentials the call sends beside the provider's own.
	mcpTokens []*ProviderCredential
}

// withMCPTokens adds the credentials req holds for its MCP servers.
func (c *callSpec) withMCPTokens(req LlmRequest) *callSpec {
	for _, tool := range req.ProviderTools {
		switch t := tool.(type) {
		case MCPTool:
			for _, server := range t.Servers {
				if server.Authorization != nil {
					c.mcpTokens = append(c.mcpTokens, server.Authorization)
				}
			}
		case WebSearchTool, WebFetchTool, CodeExecutionTool, FileSearchTool, ToolSearchTool:
		}
	}
	return c
}

func dispatchCall(model string, readUsage usageReader) *callSpec {
	return &callSpec{operation: OperationDispatch, model: model, started: time.Now(), readUsage: readUsage}
}

func dispatchStreamCall(model string) *callSpec {
	return &callSpec{operation: OperationDispatchStream, model: model, started: time.Now()}
}

// listModelsCall is one list_models call; every page request of it shares the call's clock.
func listModelsCall() *callSpec {
	return &callSpec{operation: OperationListModels, started: time.Now()}
}

func embedCall(model string, readUsage usageReader) *callSpec {
	return &callSpec{operation: OperationEmbed, model: model, started: time.Now(), readUsage: readUsage}
}

func transcribeCall(model string, readUsage usageReader) *callSpec {
	return &callSpec{operation: OperationTranscribe, model: model, started: time.Now(), readUsage: readUsage}
}

func generateImageCall(model string, readUsage usageReader) *callSpec {
	return &callSpec{operation: OperationGenerateImage, model: model, started: time.Now(), readUsage: readUsage}
}

func generateSpeechCall(model string, readUsage usageReader) *callSpec {
	return &callSpec{operation: OperationGenerateSpeech, model: model, started: time.Now(), readUsage: readUsage}
}

func generateSpeechStreamCall(model string) *callSpec {
	return &callSpec{operation: OperationGenerateSpeechStream, model: model, started: time.Now()}
}

func decideCall(model string, readUsage usageReader) *callSpec {
	return &callSpec{operation: OperationDecide, model: model, started: time.Now(), readUsage: readUsage}
}

// bodyLimit is the most bytes a 2xx body of this call may have (spec §6.1).
func (c *callSpec) bodyLimit() int64 {
	switch c.operation {
	case OperationDispatch, OperationDispatchStream, OperationListModels, OperationTranscribe, OperationDecide:
		return maxResponseBodyBytes
	case OperationEmbed, OperationGenerateImage, OperationGenerateSpeech, OperationGenerateSpeechStream:
		return maxDataResponseBodyBytes
	}
	return maxResponseBodyBytes
}

// errorResponse is a non-2xx response as an adapter's classifier sees it: the adapter owns the vendor's
// error format and the 429 reason; the egress has already read the delay hint (the headers', else a
// 429's body hint). afterHead is whether it is an error object after a 2xx head, read as an answer with the
// status it gives.
type errorResponse struct {
	status     int
	body       []byte
	retryAfter *time.Duration
	kind       ProviderKind
	afterHead  bool
}

// retryAfterSeconds is the delay hint in whole seconds, as a rate_limited error carries it, nil without one.
func (r errorResponse) retryAfterSeconds() *uint64 {
	if r.retryAfter == nil {
		return nil
	}
	seconds := ceilSeconds(durationMs(*r.retryAfter))
	return &seconds
}

// rateLimited is the rate_limited error of the response, with its delay hint and the vendor's error text, which is the
// text a status error of it has.
func (r errorResponse) rateLimited(reason RateLimitReason, text string) *LlmProviderError {
	err := NewRateLimitedErrorWithReason(reason, r.retryAfterSeconds())
	err.Message = text
	return err
}

// classifier turns a non-2xx response into the call's error.
type classifier func(errorResponse) *LlmProviderError

// classifyGenericStatus classifies a non-2xx status after the vendor-specific checks: 402 as spent credit and
// 429 with the body's reason, both rate_limited with the hint rounded up to whole seconds, 408 and 5xx as
// transient, any other as status.
func classifyGenericStatus(r errorResponse, message string) *LlmProviderError {
	switch r.status {
	case http.StatusPaymentRequired:
		return r.rateLimited(RateLimitReasonQuota, message)
	case http.StatusTooManyRequests:
		return r.rateLimited(RateLimitReasonFor(r.kind, r.body), message)
	}
	if r.status == http.StatusRequestTimeout || (r.status >= 500 && r.status <= 599) {
		return NewTransientError(uint16(r.status), message)
	}
	return NewStatusError(uint16(r.status), message)
}

// permitGuard is an admitted attempt's permit (spec §6.2.5). It is released exactly once: with the
// attempt's outcome, or as cancelled with the 2xx status when a stream is closed or cancelled first. A
// panicking Release is recovered. The usage the attempt's answer states goes to the permit and to the observed call
// alike. A nil guard does nothing.
type permitGuard struct {
	mu          sync.Mutex
	permit      Permit        // nil without a limiter
	call        *observedCall // nil without an observer
	usage       *TokenUsage
	httpStatus  *int
	safeHeaders map[string]string
}

func newPermitGuard(ctx context.Context, permit Permit) *permitGuard {
	return &permitGuard{permit: permit, call: callFromContext(ctx)}
}

// head records that the attempt's response head arrived.
func (g *permitGuard) head(status int, headers http.Header) {
	if g == nil {
		return
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.permit == nil {
		return
	}
	g.httpStatus = &status
	g.safeHeaders = CaptureSafeHeaders(headers)
}

// stated notes the usage the answer has stated so far; nil when it has stated none.
func (g *permitGuard) stated(usage *TokenUsage) {
	if g == nil || usage == nil {
		return
	}
	// Each holder gets its own copy, of the counts: the caller has the one in a chunk or in the response.
	g.mu.Lock()
	g.usage = usage.counts()
	g.mu.Unlock()
	if g.call != nil {
		g.call.usage.Store(usage.counts())
	}
}

func (g *permitGuard) release(err *LlmProviderError, retryAfter *time.Duration) {
	if g == nil {
		return
	}
	// The limiter gets its own copy: the call returns err itself.
	if err != nil {
		own := *err
		err = &own
	}
	g.mu.Lock()
	permit := g.permit
	g.permit = nil
	outcome := AttemptOutcome{
		HTTPStatus:  g.httpStatus,
		Error:       err,
		RetryAfter:  retryAfter,
		SafeHeaders: g.safeHeaders,
		Usage:       g.usage,
	}
	g.mu.Unlock()
	if permit == nil {
		return
	}
	if outcome.SafeHeaders == nil {
		outcome.SafeHeaders = map[string]string{}
	}
	contain(func() { permit.Release(outcome) })
}

func (g *permitGuard) releaseCancelled() {
	g.release(NewCancelledError(), nil)
}

// bounds is how one kind of request bounds its attempts: a unary call by one deadline over the whole
// call, waits included; a stream by awaiting_response per attempt (deadline zero).
type bounds struct {
	deadline time.Time
	phase    UpstreamTimeoutPhase
}

func (b bounds) timeout() *LlmProviderError {
	return NewUpstreamTimeoutError(b.phase)
}

// remaining is the time left before a unary call's deadline, or the per-attempt awaiting_response.
func (e *httpEgress) remaining(b bounds) (time.Duration, *LlmProviderError) {
	if b.deadline.IsZero() {
		return e.options.AwaitingResponse, nil
	}
	rem := time.Until(b.deadline)
	if rem <= 0 {
		return 0, b.timeout()
	}
	return rem, nil
}

// failure is an attempt that failed before any 2xx response head arrived.
type failure struct {
	err        *LlmProviderError
	status     int // 0 when no response head arrived
	headers    http.Header
	retryAfter *time.Duration
	duration   time.Duration
}

// unaryCall runs a unary request through the attempt loop (spec §6.2.1) within one unary_deadline,
// then reads and parses the 2xx body. classify turns a non-2xx response into the call's error; parse
// turns the 2xx body into the result, whose usage is reported to the limiter and the observer. When it fails, call
// reads the usage that is in the body.
func unaryCall[T any](
	e *httpEgress,
	ctx context.Context,
	call *callSpec,
	build reqBuilder,
	classify classifier,
	parse func(body []byte) (T, error),
	usage func(T) *TokenUsage,
) (T, error) {
	return unaryTypedCall(e, ctx, call, build, classify,
		func(_ string, body []byte) (T, error) { return parse(body) }, usage)
}

// unaryTypedCall is unaryCall for an answer whose Content-Type says what its body is: parse gets the header,
// empty when there is none.
func unaryTypedCall[T any](
	e *httpEgress,
	ctx context.Context,
	call *callSpec,
	build reqBuilder,
	classify classifier,
	parse func(contentType string, body []byte) (T, error),
	usage func(T) *TokenUsage,
) (T, error) {
	var zero T
	secrets, end, endedErr := e.begin(ctx, call)
	if endedErr != nil {
		return zero, endedErr
	}
	defer end()
	b := bounds{deadline: time.Now().Add(e.options.UnaryDeadline), phase: TimeoutPhaseRequestDeadline}
	resp, cancelReq, permit, err := e.attempts(ctx, call, secrets, b, build, classify)
	if err != nil {
		return zero, err
	}
	body, readErr := e.readSuccessBody(ctx, resp, cancelReq, b, call.bodyLimit())
	if readErr != nil {
		readErr = secrets.clean(readErr)
		permit.release(readErr, nil)
		return zero, readErr
	}
	value, parseErr := parse(resp.Header.Get(headerContentType), body)
	if parseErr != nil {
		pe := secrets.clean(asProviderError(parseErr))
		permit.stated(usageIn(body, call.readUsage))
		permit.release(pe, nil)
		return zero, pe
	}
	permit.stated(usage(value))
	permit.release(nil, nil)
	return value, nil
}

// usageIn is the usage in the body of a 2xx answer that failed; nil when the body is not JSON.
func usageIn(body []byte, readUsage usageReader) *TokenUsage {
	if readUsage == nil {
		return nil
	}
	answer, err := decodeJSONMap(body)
	if err != nil {
		return nil
	}
	return readUsage(answer)
}

// noUsage is the usage function of a request whose result carries none (a list_models page).
func noUsage[T any](T) *TokenUsage { return nil }

// readSuccessBody reads a 2xx unary body within the call's deadline, capped at limit
// (larger fails as parse).
func (e *httpEgress) readSuccessBody(
	ctx context.Context,
	resp *http.Response,
	cancelReq context.CancelFunc,
	b bounds,
	limit int64,
) ([]byte, *LlmProviderError) {
	defer func() {
		_ = resp.Body.Close()
		cancelReq()
	}()
	if ctx.Err() != nil {
		return nil, NewCancelledError()
	}
	rem, err := e.remaining(b)
	if err != nil {
		return nil, err
	}
	body, readErr := e.readBody(ctx, resp, cancelReq, rem, b.phase, limit+1)
	if readErr != nil {
		return nil, readErr
	}
	if int64(len(body)) > limit {
		return nil, NewParseError(fmt.Sprintf("response body exceeds %d bytes", limit))
	}
	return body, nil
}

// readBody reads at most limit bytes of resp's body under ctx and timeout. A read that times out or breaks
// off returns what had arrived beside its error.
func (e *httpEgress) readBody(
	ctx context.Context,
	resp *http.Response,
	cancelReq context.CancelFunc,
	timeout time.Duration,
	phase UpstreamTimeoutPhase,
	limit int64,
) ([]byte, *LlmProviderError) {
	var timedOut atomic.Bool
	timer := time.AfterFunc(timeout, func() {
		timedOut.Store(true)
		cancelReq()
	})
	defer timer.Stop()
	body, err := io.ReadAll(io.LimitReader(resp.Body, limit))
	stoppedBeforeFire := timer.Stop()
	if ctx.Err() != nil {
		return nil, NewCancelledError()
	}
	if err != nil {
		if !stoppedBeforeFire || timedOut.Load() || isTimeoutError(err) {
			return body, NewUpstreamTimeoutError(phase)
		}
		return body, NewHTTPError(err.Error())
	}
	return body, nil
}

// readStreamBody reads the whole body of a stream's head, up to limit bytes, with idle bounding each wait for the
// next bytes, as stream_idle bounds the time between bytes of a stream (spec §6.1).
func readStreamBody(
	ctx context.Context,
	resp *http.Response,
	cancelReq context.CancelFunc,
	idle time.Duration,
	limit int64,
) ([]byte, *LlmProviderError) {
	defer func() {
		_ = resp.Body.Close()
		cancelReq()
	}()
	if ctx.Err() != nil {
		return nil, NewCancelledError()
	}
	var timedOut atomic.Bool
	timer := time.AfterFunc(idle, func() {
		timedOut.Store(true)
		cancelReq()
	})
	defer timer.Stop()
	body, err := io.ReadAll(io.LimitReader(idleReader{resp.Body, timer, idle}, limit+1))
	if ctx.Err() != nil {
		return nil, NewCancelledError()
	}
	if err != nil {
		if timedOut.Load() || isTimeoutError(err) {
			return nil, NewUpstreamTimeoutError(TimeoutPhaseStreamIdle)
		}
		return nil, NewHTTPError(err.Error())
	}
	if int64(len(body)) > limit {
		return nil, NewParseError(fmt.Sprintf("response body exceeds %d bytes", limit))
	}
	return body, nil
}

// idleReader restarts timer after every read that gave bytes.
type idleReader struct {
	r     io.Reader
	timer *time.Timer
	idle  time.Duration
}

func (i idleReader) Read(p []byte) (int, error) {
	n, err := i.r.Read(p)
	if n > 0 {
		i.timer.Reset(i.idle)
	}
	return n, err
}

// streamHead is a streaming response whose 2xx head arrived, with the permit its stream releases, the secrets that
// are kept out of its errors, and the end its stream calls once, after the body is closed.
type streamHead struct {
	resp      *http.Response
	cancelReq context.CancelFunc
	permit    *permitGuard
	secrets   *sentSecrets
	end       func()
}

// stream runs a streaming request through the attempt loop (spec §6.2.1), each attempt bounded by
// awaiting_response, until a 2xx head arrives.
func (e *httpEgress) stream(
	ctx context.Context,
	call *callSpec,
	build reqBuilder,
	classify classifier,
) (head *streamHead, err error) {
	secrets, end, endedErr := e.begin(ctx, call)
	if endedErr != nil {
		return nil, endedErr
	}
	defer func() {
		if head == nil {
			end()
		}
	}()
	b := bounds{phase: TimeoutPhaseAwaitingResponse}
	resp, cancelReq, permit, err := e.attempts(ctx, call, secrets, b, build, classify)
	if err != nil {
		return nil, err
	}
	return &streamHead{resp: resp, cancelReq: cancelReq, permit: permit, secrets: secrets, end: end}, nil
}

// attempts is the attempt loop (spec §6.2.1): admit, send, classify (a 2xx head calls the policy's
// OnSuccess), release, decide. It returns the
// first response with a 2xx head, its request's cancel function and its still-held permit, or the
// call's error, without the secrets the call sent. A 2xx answer with a content coding ends the call as parse.
func (e *httpEgress) attempts(
	ctx context.Context,
	call *callSpec,
	secrets *sentSecrets,
	b bounds,
	build reqBuilder,
	classify classifier,
) (*http.Response, context.CancelFunc, *permitGuard, error) {
	for attempt := 1; ; attempt++ {
		if err := e.ended(ctx); err != nil {
			return nil, nil, nil, err
		}
		permit, queued, admitErr := e.admit(ctx, call, b)
		if admitErr != nil {
			return nil, nil, nil, admitErr
		}
		stepTimeout, lateErr := e.stillAllowed(ctx, b)
		if lateErr != nil {
			permit.release(lateErr, nil)
			return nil, nil, nil, lateErr
		}
		// Built only once admitted: what was closed while the call waited fails here and sends nothing.
		reqCtx, cancelReq := context.WithCancel(ctx)
		req, err := e.attemptRequest(ctx, reqCtx, build)
		if err != nil {
			cancelReq()
			buildErr := secrets.clean(asProviderError(err))
			permit.release(buildErr, nil)
			return nil, nil, nil, buildErr
		}
		sent := e.sendAttempt(req, stepTimeout, cancelReq)
		f, failed := e.classifyAttempt(ctx, b, classify, permit, sent, cancelReq)
		if !failed {
			reportAttempt(ctx, sent.resp.StatusCode, sent.resp.Header, sent.duration, nil, queued)
			e.onSuccess(call)
			return acceptHead(sent.resp, cancelReq, permit)
		}
		// Classified from the vendor's own text; from here on nobody sees that text (spec §2.6).
		f.err = secrets.clean(f.err)
		permit.release(f.err, f.retryAfter)

		delay, stopErr := e.decideRetry(ctx, call, attempt, f, queued)
		if stopErr != nil {
			return nil, nil, nil, stopErr
		}
		if err := e.wait(ctx, b, delay); err != nil {
			return nil, nil, nil, err
		}
	}
}

// acceptHead hands on the response with a 2xx head, its request's cancel function and its permit, or ends all three
// when the response has a content coding.
func acceptHead(
	resp *http.Response,
	cancelReq context.CancelFunc,
	permit *permitGuard,
) (*http.Response, context.CancelFunc, *permitGuard, error) {
	if !isContentEncoded(resp.Header) {
		return resp, cancelReq, permit, nil
	}
	_ = resp.Body.Close()
	cancelReq()
	refused := NewParseError("response is content-encoded although identity was requested")
	permit.release(refused, nil)
	return nil, nil, nil, refused
}

// stillAllowed is the time an admitted attempt may take, or why it may no longer be sent: the wait for the limiter used
// up the call's deadline, or the call ended meanwhile.
func (e *httpEgress) stillAllowed(ctx context.Context, b bounds) (time.Duration, *LlmProviderError) {
	stepTimeout, err := e.remaining(b)
	if err != nil {
		return 0, err
	}
	return stepTimeout, e.ended(ctx)
}

// attemptRequest is the request of one attempt under reqCtx, with the headers that every request has; ctx is the
// caller's.
func (e *httpEgress) attemptRequest(ctx, reqCtx context.Context, build reqBuilder) (*http.Request, error) {
	req, err := build(reqCtx)
	if err != nil {
		return nil, err
	}
	if refused := e.addTraceContext(ctx, req); refused != nil {
		return nil, refused
	}
	// Every request asks for a body as it is (spec §6.1); a header of our own also stops net/http from
	// asking for gzip and inflating it.
	req.Header.Set("Accept-Encoding", "identity")
	return req, nil
}

// sentAttempt is what sending one attempt gave, before it is classified.
type sentAttempt struct {
	resp *http.Response
	err  error
	// stoppedBeforeFire is whether the attempt ended before a timer of it fired.
	stoppedBeforeFire bool
	// timedOut is set when a timer fired and cancelled the request.
	timedOut *atomic.Bool
	duration time.Duration
}

// connecting is req with one limit for opening its connection, from the dial to the end of the TLS handshake, a proxy's
// tunnel included: expire is called when it is over. net/http has a limit for each step, and its own for the tunnel.
// stop ends the limit when the request is over.
func connecting(req *http.Request, limit time.Duration, expire func()) (traced *http.Request, stop func() bool) {
	timer := time.AfterFunc(limit, expire)
	return req.WithContext(httptrace.WithClientTrace(req.Context(), &httptrace.ClientTrace{
		// Called again when a kept connection turned out to be closed and net/http opens another.
		GetConn: func(string) { timer.Reset(limit) },
		GotConn: func(httptrace.GotConnInfo) { timer.Stop() },
	})), timer.Stop
}

// sendAttempt sends the built request (spec §6.2.1, step 2) under stepTimeout, awaiting_response or what
// is left of a unary call's deadline: when it fires, the timer cancels the request. So does ConnectTimeout while the
// connection is being opened (spec §6.1).
func (e *httpEgress) sendAttempt(req *http.Request, stepTimeout time.Duration, cancelReq context.CancelFunc) sentAttempt {
	timedOut := &atomic.Bool{}
	expire := func() {
		timedOut.Store(true)
		cancelReq()
	}
	timer := time.AfterFunc(stepTimeout, expire)
	sentAt := time.Now()
	traced, stopConnecting := connecting(req, e.options.ConnectTimeout, expire)
	resp, err := e.transport.RoundTrip(traced)
	stopConnecting()
	stoppedBeforeFire := timer.Stop() && !timedOut.Load()
	return sentAttempt{
		resp:              resp,
		err:               err,
		stoppedBeforeFire: stoppedBeforeFire,
		timedOut:          timedOut,
		duration:          time.Since(sentAt),
	}
}

// classifyAttempt classifies a sent attempt (spec §6.2.1, step 3): the caller's cancellation, a transport
// error, a timeout, or a response head, which the permit sees. It returns failed false for a 2xx head,
// whose response stays open; every other outcome is the failure the call would return, and its response
// and request are done with.
func (e *httpEgress) classifyAttempt(
	ctx context.Context,
	b bounds,
	classify classifier,
	permit *permitGuard,
	sent sentAttempt,
	cancelReq context.CancelFunc,
) (f failure, failed bool) {
	switch {
	case ctx.Err() != nil:
		if sent.resp != nil {
			_ = sent.resp.Body.Close()
		}
		cancelReq()
		return failure{err: NewCancelledError(), duration: sent.duration}, true
	case sent.err != nil:
		cancelReq()
		f = failure{err: NewHTTPError(sent.err.Error()), duration: sent.duration}
		if !sent.stoppedBeforeFire || sent.timedOut.Load() || isTimeoutError(sent.err) {
			f.err = b.timeout()
		}
		return f, true
	case !sent.stoppedBeforeFire:
		_ = sent.resp.Body.Close()
		cancelReq()
		return failure{err: b.timeout(), duration: sent.duration}, true
	}
	status := sent.resp.StatusCode
	permit.head(status, sent.resp.Header)
	if status >= 200 && status < 300 {
		return failure{}, false
	}
	return e.classifyErrorResponse(ctx, sent.resp, cancelReq, b, classify, sent.duration), true
}

// classifyErrorResponse reads a non-2xx response's body and turns it into the call's error with the
// response's delay hint: a header hint wins, and a 429's body may give one (spec §6.2.4).
func (e *httpEgress) classifyErrorResponse(
	ctx context.Context,
	resp *http.Response,
	cancelReq context.CancelFunc,
	b bounds,
	classify classifier,
	duration time.Duration,
) failure {
	status := resp.StatusCode
	headers := resp.Header.Clone()
	f := failure{status: status, headers: headers, duration: duration}
	if hint, ok := ParseDelayHint(headers, time.Now()); ok {
		f.retryAfter = &hint
	}
	body, readErr := e.readErrorBody(ctx, resp, cancelReq, b, duration)
	if readErr != nil {
		f.err = readErr
		return f
	}
	// The status decides the error: bytes that are not UTF-8 are replaced, so that the rest stays readable (spec §7,
	// "Encoding of vendor JSON").
	body = []byte(decodeUTF8(body))
	if f.retryAfter == nil && status == http.StatusTooManyRequests {
		if ms, ok := BodyDelayHint(e.kind, body, time.Now()); ok {
			hint := saturatingDuration(uint64(ms), time.Millisecond)
			f.retryAfter = &hint
		}
	}
	f.err = classify(errorResponse{status: status, body: body, retryAfter: f.retryAfter, kind: e.kind})
	if f.err == nil {
		f.err = NewInternalError(fmt.Sprintf("HTTP status %d was not classified", status))
	}
	return f
}

// decideRetry is the decide step (spec §6.2.1, step 5): a failure retryable in kind (a non-2xx, non-3xx
// status, a transport error or a timeout, all before any 2xx head; never a cancellation or a refused
// redirect) asks the policy, and the attempt is reported with the wait it chose. It returns the delay
// before the next attempt, or the error that ends the call.
func (e *httpEgress) decideRetry(
	ctx context.Context,
	call *callSpec,
	attempt int,
	f failure,
	queued *time.Duration,
) (time.Duration, *LlmProviderError) {
	var decision RetryDecision = RetryDecisionStop{}
	redirect := f.status >= 300 && f.status < 400
	// The vendor says that the request must not be sent again (spec §6.2.1).
	refused := f.headers.Get("X-Should-Retry") == "false"
	if !redirect && !refused && f.err.Kind != ErrKindCancelled {
		decision = e.decide(call, attempt, f)
	}
	retry, invalid := checkDecision(decision)
	if invalid != nil {
		reportAttempt(ctx, f.status, f.headers, f.duration, nil, queued)
		return 0, invalid
	}
	if retry == nil {
		reportAttempt(ctx, f.status, f.headers, f.duration, nil, queued)
		return 0, f.err
	}
	reportAttempt(ctx, f.status, f.headers, f.duration, &RetryWait{DelayMs: millis(retry.Delay), Source: retry.Source}, queued)
	return retry.Delay, nil
}

// checkDecision reads a policy's decision (spec §6.2.2): nil for RetryDecisionStop, the retry for a
// valid RetryDecisionRetry, and an internal error for anything else: no decision, a value of another
// type (also one that embeds RetryDecisionStop or RetryDecisionRetry: the type switch matches exact
// types only), a Source outside RetrySource, or a delay that is negative or not whole milliseconds. An
// invalid decision is never read as stop, and never as a retry without a wait.
func checkDecision(decision RetryDecision) (*RetryDecisionRetry, *LlmProviderError) {
	switch d := decision.(type) {
	case RetryDecisionStop:
		return nil, nil
	case RetryDecisionRetry:
		if !d.Source.IsValid() {
			return nil, NewInternalError(fmt.Sprintf("retry policy returned a retry with source %q, which is not a RetrySource", d.Source))
		}
		if d.Delay < 0 || d.Delay%time.Millisecond != 0 {
			return nil, NewInternalError("retry policy returned a delay that is negative or not a whole number of milliseconds")
		}
		return &d, nil
	case nil:
		return nil, NewInternalError("retry policy returned no decision")
	}
	return nil, NewInternalError(fmt.Sprintf("retry policy returned a decision of type %T, which is neither RetryDecisionStop nor RetryDecisionRetry", decision))
}

// readErrorBody reads a non-2xx body, truncated at maxErrorBodyBytes, within a unary call's deadline or
// what the wait for the head left of a stream attempt's awaiting_response. The status has already decided
// the error, so a body that breaks off or is not there in time is what arrived of it, and one with a
// content coding is not read, as if there were none; only a cancellation fails (spec §6.1).
func (e *httpEgress) readErrorBody(
	ctx context.Context,
	resp *http.Response,
	cancelReq context.CancelFunc,
	b bounds,
	untilHead time.Duration,
) ([]byte, *LlmProviderError) {
	defer func() {
		_ = resp.Body.Close()
		cancelReq()
	}()
	if ctx.Err() != nil {
		return nil, NewCancelledError()
	}
	if isContentEncoded(resp.Header) {
		return nil, nil
	}
	timeout := max(e.options.AwaitingResponse-untilHead, 0)
	if !b.deadline.IsZero() {
		timeout = max(time.Until(b.deadline), 0)
	}
	body, err := e.readBody(ctx, resp, cancelReq, timeout, b.phase, maxErrorBodyBytes)
	if err != nil && err.Kind == ErrKindCancelled {
		return nil, err
	}
	return body, nil
}

// admit asks the limiter, when one is set, to admit the attempt; it returns the permit and the time
// spent waiting. A unary call's deadline bounds the wait, and the provider's close ends it.
func (e *httpEgress) admit(ctx context.Context, call *callSpec, b bounds) (*permitGuard, *time.Duration, *LlmProviderError) {
	limiter := e.options.Limiter
	if limiter == nil {
		return newPermitGuard(ctx, nil), nil, nil
	}
	info := e.callInfo(call)
	acquireCtx, cancel := context.WithCancel(callerContext(ctx))
	defer cancel()
	defer context.AfterFunc(e.closing, cancel)()
	if !b.deadline.IsZero() {
		var cancelDeadline context.CancelFunc
		acquireCtx, cancelDeadline = context.WithDeadline(acquireCtx, b.deadline)
		defer cancelDeadline()
	}
	started := time.Now()
	permit, err, panicked := acquireContained(limiter, acquireCtx, info)
	queued := time.Since(started)
	if panicked {
		return nil, nil, NewInternalError("limiter acquire panicked")
	}
	if ctx.Err() != nil {
		newPermitGuard(ctx, permit).releaseCancelled()
		return nil, nil, NewCancelledError()
	}
	if err != nil {
		var pe *LlmProviderError
		isProviderErr := errors.As(err, &pe)
		switch {
		case isProviderErr && pe.Kind != ErrKindCancelled:
			return nil, nil, pe
		case e.closing.Err() != nil:
			return nil, nil, e.ended(ctx)
		case errors.Is(acquireCtx.Err(), context.DeadlineExceeded):
			return nil, nil, b.timeout()
		case isProviderErr:
			return nil, nil, pe
		}
		return nil, nil, NewInternalError("limiter acquire failed: " + err.Error())
	}
	if permit == nil {
		return nil, nil, NewInternalError("limiter acquire returned neither a permit nor an error")
	}
	return newPermitGuard(ctx, permit), &queued, nil
}

// acquireContained calls Acquire, recovering a panic.
func acquireContained(limiter Limiter, ctx context.Context, info CallInfo) (permit Permit, err error, panicked bool) {
	defer func() {
		if recover() != nil {
			permit, err, panicked = nil, nil, true
		}
	}()
	permit, err = limiter.Acquire(ctx, info)
	return permit, err, false
}

func (e *httpEgress) callInfo(call *callSpec) CallInfo {
	return CallInfo{Operation: call.operation, Provider: e.provider, ProviderKind: e.kind, Model: call.model}
}

// onSuccess tells the retry policy, when it implements SuccessRecorder, that an attempt got a 2xx head
// (spec §6.2.2); a panic inside it is recovered and ignored.
func (e *httpEgress) onSuccess(call *callSpec) {
	recorder, ok := e.options.RetryPolicy.(SuccessRecorder)
	if !ok {
		return
	}
	defer func() { _ = recover() }()
	recorder.OnSuccess(e.callInfo(call))
}

// decide calls the retry policy; a panic inside it counts as RetryDecisionStop (spec §6.2.2).
func (e *httpEgress) decide(call *callSpec, attempt int, f failure) (decision RetryDecision) {
	// The policy gets its own copy: the call returns f.err itself.
	own := *f.err
	rc := RetryContext{
		Operation:    call.operation,
		Provider:     e.provider,
		ProviderKind: e.kind,
		Model:        call.model,
		Attempt:      attempt,
		Elapsed:      time.Since(call.started),
		Error:        &own,
		RetryAfter:   f.retryAfter,
	}
	defer func() {
		if recover() != nil {
			decision = RetryDecisionStop{}
		}
	}()
	return e.options.RetryPolicy.Decide(rc)
}

// wait sleeps a retry's delay; a cancellation or the provider's close ends it at once. A wait that would outlast a unary
// call's deadline ends at the deadline as upstream_timeout.
func (e *httpEgress) wait(ctx context.Context, b bounds, delay time.Duration) *LlmProviderError {
	if delay == 0 {
		return nil
	}
	var timeoutErr *LlmProviderError
	if err := e.ended(ctx); err != nil {
		return err
	}
	if !b.deadline.IsZero() {
		rem, err := e.remaining(b)
		if err != nil {
			return err
		}
		if delay >= rem {
			delay, timeoutErr = rem, b.timeout()
		}
	}
	t := time.NewTimer(delay)
	defer t.Stop()
	select {
	case <-ctx.Done():
	case <-e.closing.Done():
	case <-t.C:
		if e.ended(ctx) == nil {
			return timeoutErr
		}
	}
	return e.ended(ctx)
}

type rawReadResult struct {
	data []byte
	err  error
}

// refuseStream reads the whole body of a stream's 2xx head that the call refuses, within the call's body limit
// and stream_idle, and ends the call with the error refuse makes of it; the permit is released with that error.
func (e *httpEgress) refuseStream(
	ctx context.Context,
	call *callSpec,
	head *streamHead,
	refuse func(body []byte) error,
) error {
	defer head.end()
	body, err := readStreamBody(ctx, head.resp, head.cancelReq, e.options.StreamIdle, call.bodyLimit())
	if err == nil {
		err = NewInternalError("the refused stream has no error")
		if refused := refuse(body); refused != nil {
			err = asProviderError(refused)
		}
	}
	err = head.secrets.clean(err)
	head.permit.release(err, nil)
	return err
}

// statedItems is chunks, each with the usage the answer had stated by then (spec §6.5).
func statedItems[C any](chunks []C, usage *TokenUsage) []chunkItem[C] {
	items := make([]chunkItem[C], len(chunks))
	for i, chunk := range chunks {
		items[i] = chunkItem[C]{chunk: chunk, usage: usage}
	}
	return items
}

// chunkDecoder turns the bytes of a response body into chunks. Each method returns the chunks it read before
// an error together with that error, so that they reach the caller before it. push owns data.
type chunkDecoder[C any] interface {
	// push returns the chunks the next bytes of the body complete.
	push(data []byte) ([]chunkItem[C], error)
	// finish returns the last chunks, once the body ended.
	finish() ([]chunkItem[C], error)
	// usage is the usage the body has stated so far, also in a piece that failed; nil when it has stated none.
	usage() *TokenUsage
}

// eventTranslator turns the events of one stream into chunks.
type eventTranslator[C any] interface {
	translate(ev SSEEvent) ([]C, error)
	// usage is the usage the events have stated so far, the one that failed included; nil when they have stated none.
	usage() *TokenUsage
}

// sseDecoder reads text/event-stream, each event through its translator.
type sseDecoder[C any] struct {
	parser     *SSEParser
	translator eventTranslator[C]
}

func newSSEDecoder[C any](translator eventTranslator[C]) *sseDecoder[C] {
	return &sseDecoder[C]{parser: NewSSEParser(), translator: translator}
}

func (d *sseDecoder[C]) usage() *TokenUsage { return d.translator.usage() }

func (d *sseDecoder[C]) push(data []byte) ([]chunkItem[C], error) {
	events, err := d.parser.PushBytes(data)
	if err != nil {
		return nil, sseErrorToProviderError(err)
	}
	return d.translateAll(events)
}

func (d *sseDecoder[C]) finish() ([]chunkItem[C], error) {
	events, err := d.parser.Finish()
	if err != nil {
		return nil, sseErrorToProviderError(err)
	}
	return d.translateAll(events)
}

// translateAll translates events in order; an event that fails adds no chunk.
func (d *sseDecoder[C]) translateAll(events []SSEEvent) ([]chunkItem[C], error) {
	var out []chunkItem[C]
	for _, ev := range events {
		chunks, err := d.translator.translate(ev)
		if err != nil {
			return out, err
		}
		out = append(out, statedItems(chunks, d.translator.usage())...)
	}
	return out, nil
}

// spawnSSEStream drives an HTTP SSE response stream with raw-byte stream_idle liveness,
// biased cancellation, and prompt teardown when the consumer calls Close().
func (e *httpEgress) spawnSSEStream(
	ctx context.Context,
	head *streamHead,
	initialChunks []StreamingChunk,
	translator eventTranslator[StreamingChunk],
) *ChunkStream {
	return &ChunkStream{r: spawnStream(e, ctx, head, initialChunks, newSSEDecoder(translator), isOutputChunk)}
}

// spawnStream drives a response stream whose body decoder reads, with raw-byte stream_idle liveness, biased
// cancellation, and prompt teardown when the consumer calls Close(). The permit is released with what the consumer
// saw: the end it read, the error it read, or cancelled when it closes the stream or cancels the call first, however
// far the producer had got. The usage is that of the last chunk it took, or all that the body stated once it saw the
// end or the error.
func spawnStream[C any](
	e *httpEgress,
	ctx context.Context,
	head *streamHead,
	initialChunks []C,
	decoder chunkDecoder[C],
	isOutput func(C) bool,
) *chunkReader[C] {
	p := &streamProducer[C]{
		resp:         head.resp,
		cancelReq:    head.cancelReq,
		permit:       head.permit,
		secrets:      head.secrets,
		end:          head.end,
		decoder:      decoder,
		idle:         e.options.StreamIdle,
		outCh:        make(chan chunkItem[C], 32),
		consumerDone: make(chan struct{}),
	}
	producerDone := make(chan struct{})

	// A caller that cancels may never read the stream again.
	unwatch := context.AfterFunc(ctx, p.permit.releaseCancelled)

	// Close waits for the producer to stop, so the stream's permit is released when Close returns.
	closeFn := sync.OnceFunc(func() {
		close(p.consumerDone)
		p.cancelReq()
		<-producerDone
		unwatch()
		p.permit.releaseCancelled()
	})

	go func() {
		defer close(producerDone)
		p.run(ctx, initialChunks)
	}()

	reader := newChunkReader(ctx, p.outCh, closeFn, isOutput)
	reader.stated = p.permit.stated
	// Dropped without Close, nobody can end the stream any more. A goroutine of its own, since all cleanups share one.
	runtime.AddCleanup(reader, func(end func()) { go end() }, closeFn)
	reader.settle = func(err error) {
		unwatch()
		switch {
		case err != nil:
			p.permit.release(asProviderError(err), nil)
		case p.completed:
			p.permit.stated(p.usage)
			p.permit.release(nil, nil)
		default:
			p.permit.releaseCancelled()
		}
	}
	return reader
}

// streamProducer is the goroutine of one response stream: it reads the body, decodes it into chunks and
// hands them to the consumer over outCh, and ends the call when it stops.
type streamProducer[C any] struct {
	resp         *http.Response
	cancelReq    context.CancelFunc
	permit       *permitGuard
	secrets      *sentSecrets
	end          func()
	decoder      chunkDecoder[C]
	idle         time.Duration
	outCh        chan chunkItem[C]
	consumerDone chan struct{}
	// usage is what a body that ended cleanly stated. The consumer reads it and completed, whether the response ended
	// cleanly, once outCh is closed.
	usage     *TokenUsage
	completed bool
}

// run hands over the initial chunks, then reads the body until the stream ends, fails, is cancelled or
// is closed.
func (p *streamProducer[C]) run(ctx context.Context, initialChunks []C) {
	defer func() {
		p.cancelReq()
		_ = p.resp.Body.Close()
		p.end()
		close(p.outCh)
	}()

	if !p.sendAll(ctx, statedItems(initialChunks, nil), nil) {
		return
	}

	rawCh := make(chan rawReadResult, 1)
	readerDone := make(chan struct{})
	stopReader := make(chan struct{})
	go p.readRaw(ctx, rawCh, readerDone, stopReader)

	defer func() {
		close(stopReader)
		p.cancelReq()
		_ = p.resp.Body.Close()
		<-readerDone
	}()

	idleTimer := time.NewTimer(p.idle)
	defer idleTimer.Stop()

	for {
		if !p.awaitNext(ctx, rawCh, idleTimer) {
			return
		}
	}
}

// readRaw reads the body in its own goroutine and passes each read on, until a read fails or ends, or
// the producer, the consumer or the caller stops it.
func (p *streamProducer[C]) readRaw(ctx context.Context, rawCh chan<- rawReadResult, readerDone chan<- struct{}, stopReader <-chan struct{}) {
	defer close(readerDone)
	for {
		buf := make([]byte, 8192)
		n, err := p.resp.Body.Read(buf)
		var data []byte
		if n > 0 {
			data = buf[:n]
		}
		select {
		case rawCh <- rawReadResult{data: data, err: err}:
		case <-stopReader:
			return
		case <-p.consumerDone:
			return
		case <-ctx.Done():
			return
		}
		if err != nil {
			return
		}
	}
}

// awaitNext waits for what comes first, with a biased check for the caller's cancellation and the
// consumer's close: the next read, the end of stream_idle, a cancellation or a close. It returns false
// once the stream ended.
func (p *streamProducer[C]) awaitNext(ctx context.Context, rawCh <-chan rawReadResult, idleTimer *time.Timer) bool {
	if ctx.Err() != nil {
		return false
	}
	select {
	case <-p.consumerDone:
		return false
	default:
	}

	select {
	case <-ctx.Done():
		return false
	case <-p.consumerDone:
		return false
	case <-idleTimer.C:
		p.expireIdle(ctx)
		return false
	case res := <-rawCh:
		return p.handleRead(ctx, res, idleTimer)
	}
}

// expireIdle ends a stream whose wire was silent for stream_idle with upstream_timeout, unless the
// caller cancelled it meanwhile.
func (p *streamProducer[C]) expireIdle(ctx context.Context) {
	if ctx.Err() != nil {
		return
	}
	idleErr := NewUpstreamTimeoutError(TimeoutPhaseStreamIdle)
	p.deliverLast(ctx, p.failed(idleErr))
}

// handleRead hands over the chunks a read's bytes complete and restarts the idle timer, then ends the
// stream when the read ended the body. It returns false once the stream ended.
func (p *streamProducer[C]) handleRead(ctx context.Context, res rawReadResult, idleTimer *time.Timer) bool {
	if ctx.Err() != nil {
		return false
	}
	if len(res.data) > 0 {
		chunks, err := p.decoder.push(res.data)
		if !p.sendAll(ctx, chunks, err) {
			return false
		}
		// Reset the raw-byte idle timer on any bytes read (including : keepalive comments), after
		// their chunks were handed over: time the consumer takes is not silence on the wire (§6.1).
		if !idleTimer.Stop() {
			select {
			case <-idleTimer.C:
			default:
			}
		}
		idleTimer.Reset(p.idle)
	}
	if res.err == nil {
		return true
	}
	p.endRead(ctx, res.err)
	return false
}

// endRead ends the stream at the read error that ended the body: at EOF the decoder's last chunks and
// a clean end, else upstream_timeout or http, unless the caller cancelled it.
func (p *streamProducer[C]) endRead(ctx context.Context, readErr error) {
	if errors.Is(readErr, io.EOF) {
		chunks, err := p.decoder.finish()
		p.completed = p.sendAll(ctx, chunks, err)
		p.usage = p.decoder.usage()
		return
	}
	if ctx.Err() != nil {
		return
	}
	var errOut *LlmProviderError
	if isTimeoutError(readErr) {
		errOut = NewUpstreamTimeoutError(TimeoutPhaseStreamIdle)
	} else {
		errOut = p.secrets.clean(NewHTTPError(readErr.Error()))
	}
	p.deliverLast(ctx, p.failed(errOut))
}

// sendItem hands one item to the consumer; false once the stream ended (the consumer closed it, or the
// caller cancelled it). A cancellation is not handed over: the consumer reads it from the same context,
// and one who has stopped reading would never take it (spec §6.2.1).
func (p *streamProducer[C]) sendItem(ctx context.Context, item chunkItem[C]) bool {
	// Biased check for consumer close or caller cancellation.
	select {
	case <-p.consumerDone:
		return false
	default:
	}
	if item.err == nil && ctx.Err() != nil {
		return false
	}
	select {
	case <-p.consumerDone:
		return false
	case <-ctx.Done():
		return false
	case p.outCh <- item:
		return true
	}
}

// failed is the item of the error that ends the stream, with the usage of every event before it and of the one that
// failed (spec §6.5).
func (p *streamProducer[C]) failed(err error) chunkItem[C] {
	return chunkItem[C]{err: err, usage: p.decoder.usage()}
}

// fail delivers the stream's error, without the secrets the call sent.
func (p *streamProducer[C]) fail(ctx context.Context, err error) {
	_ = p.sendItem(ctx, p.failed(p.secrets.clean(asProviderError(err))))
}

// sendAll hands items over in order, then fails with err when there is one; false once the stream ended.
func (p *streamProducer[C]) sendAll(ctx context.Context, items []chunkItem[C], err error) bool {
	for _, item := range items {
		if !p.sendItem(ctx, item) {
			return false
		}
	}
	if err != nil {
		p.fail(ctx, err)
		return false
	}
	return true
}

// deliverLast hands over the error that ends the stream, unless the consumer has closed it or the caller
// has cancelled it.
func (p *streamProducer[C]) deliverLast(ctx context.Context, item chunkItem[C]) {
	select {
	case p.outCh <- item:
	case <-p.consumerDone:
	case <-ctx.Done():
	}
}

func isTimeoutError(err error) bool {
	if errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return true
	}
	return false
}
