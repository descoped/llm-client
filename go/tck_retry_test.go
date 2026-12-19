package llmclient

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"path/filepath"
	"reflect"
	"sync"
	"testing"
	"time"
)

// The TCK runner of spec §6.2: the retry-policy and limiter-aimd vectors, and the scripted policy and
// recording limiter of the wire scenarios (spec §8.2).

// normalizeJSON is v through a JSON round trip, so values built here and values decoded from a TCK
// file (json.Number) compare with reflect.DeepEqual.
func normalizeJSON(v any) any {
	raw, err := json.Marshal(v)
	if err != nil {
		return fmt.Sprintf("<unmarshalable: %v>", err)
	}
	var out any
	if err := json.Unmarshal(raw, &out); err != nil {
		return fmt.Sprintf("<invalid: %v>", err)
	}
	return out
}

func jsonEqual(a, b any) bool {
	return reflect.DeepEqual(normalizeJSON(a), normalizeJSON(b))
}

func jsonFloat(m map[string]any, key string) (float64, bool) {
	switch n := m[key].(type) {
	case json.Number:
		f, err := n.Float64()
		return f, err == nil
	case float64:
		return n, true
	}
	return 0, false
}

func durationMsField(m map[string]any, key string) (time.Duration, bool) {
	v, ok := jsonUint64(m, key)
	return time.Duration(v) * time.Millisecond, ok
}

func optDurationMs(m map[string]any, key string) *time.Duration {
	if d, ok := durationMsField(m, key); ok {
		return &d
	}
	return nil
}

// jsonInt is a signed integer field, so that a negative parameter reaches the constructor's validation.
func jsonInt(m map[string]any, key string) (int, bool) {
	n, ok := m[key].(json.Number)
	if !ok {
		return 0, false
	}
	v, err := n.Int64()
	return int(v), err == nil
}

// buildShippedPolicy is a shipped policy from its TCK form: kind, durations in _ms, and random fixing r.
func buildShippedPolicy(params map[string]any) (RetryPolicy, error) {
	retry := DefaultRetryParams()
	if v, ok := jsonUint64(params, "max_retries"); ok {
		retry.MaxRetries = int(v)
	}
	if d, ok := durationMsField(params, "backoff_base_ms"); ok {
		retry.BackoffBase = d
	}
	if d, ok := durationMsField(params, "backoff_ceiling_ms"); ok {
		retry.BackoffCeiling = d
	}
	if d, ok := durationMsField(params, "max_retry_after_ms"); ok {
		retry.MaxRetryAfter = d
	}
	if r, ok := jsonFloat(params, "random"); ok {
		retry.Random = func() float64 { return r }
	}
	kind, _ := jsonString(params, "kind")
	switch kind {
	case "rate_limit":
		return NewRateLimitRetry(retry)
	case "resilient":
		maxElapsed := DefaultMaxElapsed
		if d, ok := durationMsField(params, "max_elapsed_ms"); ok {
			maxElapsed = d
		}
		budget := DefaultRetryBudgetParams()
		for name, field := range map[string]*int{
			"budget_capacity":       &budget.Capacity,
			"budget_retry_cost":     &budget.RetryCost,
			"budget_success_credit": &budget.SuccessCredit,
		} {
			if n, ok := jsonInt(params, name); ok {
				*field = n
			}
		}
		return NewResilientRetry(retry, maxElapsed, budget)
	case "none":
		return NoRetry{}, nil
	}
	return nil, fmt.Errorf("unknown policy kind %q", kind)
}

// tckError is an LlmProviderError from its TCK form {kind, reason?, retry_after_seconds?, status?, phase?}.
func tckError(v map[string]any) *LlmProviderError {
	kind, _ := jsonString(v, "kind")
	status, _ := jsonUint64(v, "status")
	switch kind {
	case "rate_limited":
		reason, _ := jsonString(v, "reason")
		var secs *uint64
		if s, ok := jsonUint64(v, "retry_after_seconds"); ok {
			secs = &s
		}
		return NewRateLimitedErrorWithReason(RateLimitReason(reason), secs)
	case "transient":
		return NewTransientError(uint16(status), "")
	case "status":
		return NewStatusError(uint16(status), "")
	case "upstream_timeout":
		phase, _ := jsonString(v, "phase")
		return NewUpstreamTimeoutError(UpstreamTimeoutPhase(phase))
	case "http":
		return NewHTTPError("")
	case "cancelled":
		return NewCancelledError()
	}
	panic("unsupported TCK error kind " + kind)
}

// errorProjection is the TCK projection of an error: its kind and the fields a case may state.
func errorProjection(e *LlmProviderError) map[string]any {
	out := map[string]any{"kind": e.KindStr()}
	switch e.Kind {
	case ErrKindRateLimited:
		out["reason"] = string(e.RateLimitReason)
		if e.RetryAfterSeconds != nil {
			out["retry_after_seconds"] = *e.RetryAfterSeconds
		}
	case ErrKindTransient, ErrKindStatus:
		out["status"] = e.Status
	case ErrKindUpstreamTimeout:
		out["phase"] = string(e.Phase)
	case ErrKindCancelled, ErrKindConfiguration, ErrKindCapabilityUnsupported, ErrKindContextExceeded,
		ErrKindFiltered, ErrKindParse, ErrKindHTTP, ErrKindInternal:
	}
	return out
}

func tckCallInfo(v map[string]any) CallInfo {
	op, _ := jsonString(v, "operation")
	provider, _ := jsonString(v, "provider")
	kind, _ := jsonString(v, "provider_kind")
	model, _ := jsonString(v, "model")
	return CallInfo{Operation: Operation(op), Provider: provider, ProviderKind: ProviderKind(kind), Model: model}
}

func callInfoJSON(info CallInfo) map[string]any {
	out := map[string]any{
		"operation":     string(info.Operation),
		"provider":      info.Provider,
		"provider_kind": string(info.ProviderKind),
	}
	if info.Model != "" {
		out["model"] = info.Model
	}
	return out
}

func tckRetryContext(v map[string]any) RetryContext {
	info := tckCallInfo(v)
	attempt, _ := jsonUint64(v, "attempt")
	elapsed, _ := durationMsField(v, "elapsed_ms")
	errMap, _ := jsonMap(v, "error")
	return RetryContext{
		Operation:    info.Operation,
		Provider:     info.Provider,
		ProviderKind: info.ProviderKind,
		Model:        info.Model,
		Attempt:      int(attempt),
		Elapsed:      elapsed,
		Error:        tckError(errMap),
		RetryAfter:   optDurationMs(v, "retry_after_ms"),
	}
}

func tckDecision(v any) RetryDecision {
	if s, ok := v.(string); ok {
		switch s {
		case "stop":
			return RetryDecisionStop{}
		case "invalid":
			// A retry every language can express and none may accept (spec §8.2).
			return RetryDecisionRetry{Delay: 1500 * time.Microsecond, Source: RetrySourceBackoff}
		}
		panic("unknown scripted decision " + s)
	}
	retry, _ := jsonMap(v.(map[string]any), "retry")
	delay, _ := durationMsField(retry, "delay_ms")
	source, _ := jsonString(retry, "source")
	return RetryDecisionRetry{Delay: delay, Source: RetrySource(source)}
}

func decisionJSON(d RetryDecision) any {
	switch d := d.(type) {
	case RetryDecisionStop:
		return "stop"
	case RetryDecisionRetry:
		return map[string]any{"delay_ms": d.Delay.Milliseconds(), "source": string(d.Source)}
	}
	return nil
}

func constructionOutcome(err error) string {
	if err == nil {
		return "ok"
	}
	if pe, ok := err.(*LlmProviderError); ok && pe.Kind == ErrKindConfiguration {
		return "configuration"
	}
	return "other"
}

func runRetryVectors(t *testing.T, root string, passed, failed *[]string) {
	doc := loadJSONFile(t, filepath.Join(root, "tck", "vectors", "retry-policy.json"))
	cases, _ := jsonSlice(doc, "cases")
	for _, rawCase := range cases {
		c := rawCase.(map[string]any)
		id, _ := jsonString(c, "id")
		op, _ := jsonString(c, "operation")

		var failure string
		switch op {
		case "parse_delay_hint":
			headers := http.Header{}
			names, _ := jsonMap(c, "headers")
			for name, value := range names {
				headers.Add(name, value.(string))
			}
			nowEpoch, _ := jsonUint64(c, "now_epoch_s")
			capMs, _ := jsonUint64(c, "cap_ms")
			var got any
			if d, ok := ParseDelayHint(headers, time.Unix(int64(nowEpoch), 0).UTC()); ok {
				got = min(uint64(d/time.Millisecond), capMs)
			}
			if !jsonEqual(got, c["expected_ms"]) {
				failure = fmt.Sprintf("got %v, exp %v", got, c["expected_ms"])
			}
		case "body_delay_hint":
			kind, _ := jsonString(c, "provider_kind")
			body, _ := jsonString(c, "body")
			nowEpoch, _ := jsonUint64(c, "now_epoch_s")
			var got any
			if ms, ok := BodyDelayHint(ProviderKind(kind), []byte(body), time.Unix(int64(nowEpoch), 0)); ok {
				got = ms
			}
			if !jsonEqual(got, c["expected_ms"]) {
				failure = fmt.Sprintf("got %v, exp %v", got, c["expected_ms"])
			}
		case "rate_limit_reason":
			kind, _ := jsonString(c, "provider_kind")
			body, _ := jsonString(c, "body")
			expected, _ := jsonString(c, "expected")
			if got := RateLimitReasonFor(ProviderKind(kind), []byte(body)); string(got) != expected {
				failure = fmt.Sprintf("got %s, exp %s", got, expected)
			}
		case "decide":
			params, _ := jsonMap(c, "policy")
			policy, err := buildShippedPolicy(params)
			if err != nil {
				failure = fmt.Sprintf("construct: %v", err)
				break
			}
			ctxMap, _ := jsonMap(c, "context")
			got := decisionJSON(policy.Decide(tckRetryContext(ctxMap)))
			if !jsonEqual(got, c["expected"]) {
				failure = fmt.Sprintf("got %v, exp %v", got, c["expected"])
			}
		case "decide_sequence":
			params, _ := jsonMap(c, "policy")
			policy, err := buildShippedPolicy(params)
			if err != nil {
				failure = fmt.Sprintf("construct: %v", err)
				break
			}
			failure = runDecideSequence(policy, c)
		case "construct_policy":
			params, _ := jsonMap(c, "policy")
			_, err := buildShippedPolicy(params)
			expected, _ := jsonString(c, "expected")
			if got := constructionOutcome(err); got != expected {
				failure = fmt.Sprintf("got %s, exp %s", got, expected)
			}
		default:
			t.Fatalf("unknown retry op %q", op)
		}

		if failure == "" {
			*passed = append(*passed, id)
		} else {
			t.Logf("FAIL %s: %s", id, failure)
			*failed = append(*failed, id)
		}
	}
}

// runDecideSequence runs the steps of a decide_sequence case in order on one policy (spec §8.1): a decide
// step compares its decision, a success step calls OnSuccess when the policy implements SuccessRecorder,
// and repeat runs a step that many times. It returns the first mismatch, or "".
func runDecideSequence(policy RetryPolicy, c map[string]any) string {
	steps, _ := jsonSlice(c, "steps")
	for n, rawStep := range steps {
		step := rawStep.(map[string]any)
		repeat := uint64(1)
		if r, ok := jsonUint64(step, "repeat"); ok {
			repeat = r
		}
		for i := range repeat {
			if info, ok := jsonMap(step, "success"); ok {
				if recorder, ok := policy.(SuccessRecorder); ok {
					recorder.OnSuccess(tckCallInfo(info))
				}
				continue
			}
			ctxMap, _ := jsonMap(step, "decide")
			got := decisionJSON(policy.Decide(tckRetryContext(ctxMap)))
			if !jsonEqual(got, step["expected"]) {
				return fmt.Sprintf("step %d (repeat %d): got %v, exp %v", n, i+1, got, step["expected"])
			}
		}
	}
	return ""
}

func tckAimdParams(v map[string]any) AimdParams {
	params := DefaultAimdParams()
	if k, ok := jsonString(v, "key"); ok {
		params.Key = AimdKey(k)
	}
	for name, field := range map[string]*int{
		"initial_limit": &params.InitialLimit,
		"min_limit":     &params.MinLimit,
		"max_limit":     &params.MaxLimit,
	} {
		if n, ok := jsonUint64(v, name); ok {
			*field = int(n)
		}
	}
	if f, ok := jsonFloat(v, "decrease_factor"); ok {
		params.DecreaseFactor = f
	}
	if f, ok := jsonFloat(v, "hinted_decrease_factor"); ok {
		params.HintedDecreaseFactor = f
	}
	if d, ok := durationMsField(v, "max_pause_ms"); ok {
		params.MaxPause = d
	}
	if d, ok := durationMsField(v, "max_queue_wait_ms"); ok {
		params.MaxQueueWait = d
	}
	return params
}

func tckOutcome(v map[string]any) AttemptOutcome {
	var outcome AttemptOutcome
	if s, ok := jsonUint64(v, "http_status"); ok {
		status := int(s)
		outcome.HTTPStatus = &status
	}
	if e, ok := jsonMap(v, "error"); ok {
		outcome.Error = tckError(e)
	}
	outcome.RetryAfter = optDurationMs(v, "retry_after_ms")
	if usage, _ := jsonBool(v, "usage"); usage {
		outcome.Usage = &TokenUsage{}
	}
	return outcome
}

func runLimiterVectors(t *testing.T, root string, passed, failed *[]string) {
	doc := loadJSONFile(t, filepath.Join(root, "tck", "vectors", "limiter-aimd.json"))
	cases, _ := jsonSlice(doc, "cases")
	for _, rawCase := range cases {
		c := rawCase.(map[string]any)
		id, _ := jsonString(c, "id")
		op, _ := jsonString(c, "operation")
		params, _ := jsonMap(c, "limiter")

		var err error
		switch op {
		case "construct_aimd":
			_, constructErr := NewAimdCore(tckAimdParams(params))
			expected, _ := jsonString(c, "expected")
			if got := constructionOutcome(constructErr); got != expected {
				err = fmt.Errorf("construct: got %s, exp %s", got, expected)
			}
		case "aimd_sequence":
			err = runAimdSequence(c, params)
		default:
			t.Fatalf("unknown limiter op %q", op)
		}

		if err == nil {
			*passed = append(*passed, id)
		} else {
			t.Logf("FAIL %s: %v", id, err)
			*failed = append(*failed, id)
		}
	}
}

func runAimdSequence(c, params map[string]any) error {
	core, err := NewAimdCore(tckAimdParams(params))
	if err != nil {
		return fmt.Errorf("construct: %v", err)
	}
	ids := map[string]uint64{}
	names := map[uint64]string{}
	idOf := func(name string) uint64 {
		id, ok := ids[name]
		if !ok {
			id = uint64(len(ids) + 1)
			ids[name] = id
			names[id] = name
		}
		return id
	}
	steps, _ := jsonSlice(c, "steps")
	for i, rawStep := range steps {
		step := rawStep.(map[string]any)
		now, _ := jsonUint64(step, "at_ms")
		var got *Step
		if name, ok := jsonString(step, "acquire"); ok {
			call, _ := jsonMap(step, "call")
			var admission any
			switch a := core.TryAcquire(tckCallInfo(call), idOf(name), now).(type) {
			case AdmissionAdmitted:
				admission = "admitted"
			case AdmissionQueued:
				admission = "queued"
			case AdmissionRefused:
				admission = map[string]any{"refused": map[string]any{"retry_after_seconds": a.RetryAfterSeconds}}
			}
			if !jsonEqual(admission, step["expect"]) {
				return fmt.Errorf("step %d: got %v, exp %v", i, admission, step["expect"])
			}
		}
		if name, ok := jsonString(step, "release"); ok {
			outcome, _ := jsonMap(step, "outcome")
			s := core.Release(idOf(name), tckOutcome(outcome), now)
			got = &s
		}
		if name, ok := jsonString(step, "withdraw"); ok {
			s := core.Withdraw(idOf(name), now)
			got = &s
		}
		if advance, _ := jsonBool(step, "advance"); advance {
			s := core.Advance(now)
			got = &s
		}
		if expected, ok := step["expect_step"]; ok {
			if got == nil {
				return fmt.Errorf("step %d: no step to compare", i)
			}
			admitted := []any{}
			for _, id := range got.Admitted {
				admitted = append(admitted, names[id])
			}
			refused := []any{}
			for _, r := range got.Refused {
				refused = append(refused, map[string]any{"id": names[r.ID], "retry_after_seconds": r.RetryAfterSeconds})
			}
			gotJSON := map[string]any{"admitted": admitted, "refused": refused}
			if !jsonEqual(gotJSON, expected) {
				return fmt.Errorf("step %d: got %v, exp %v", i, normalizeJSON(gotJSON), normalizeJSON(expected))
			}
		}
		if expected, ok := jsonMap(step, "expect_snapshot"); ok {
			info, _ := jsonMap(step, "snapshot")
			snap := core.Snapshot(tckCallInfo(info))
			limit, _ := jsonFloat(expected, "limit")
			rest := map[string]any{
				"in_flight":       snap.InFlight,
				"waiting":         snap.Waiting,
				"paused_until_ms": snap.PausedUntilMs,
			}
			expRest := map[string]any{
				"in_flight":       expected["in_flight"],
				"waiting":         expected["waiting"],
				"paused_until_ms": expected["paused_until_ms"],
			}
			if math.Abs(snap.Limit-limit) >= 1e-9 || !jsonEqual(rest, expRest) {
				return fmt.Errorf("step %d: snapshot %+v (paused %v), exp %v", i, snap, normalizeJSON(snap.PausedUntilMs), normalizeJSON(expected))
			}
		}
	}
	return nil
}

// scriptedPolicy is a caller's own policy (spec §8.2): it returns the scripted decisions in order, then
// stop, and records every context it receives and the CallInfo of every success.
type scriptedPolicy struct {
	mu        sync.Mutex
	decisions []RetryDecision
	contexts  []any
	successes []any
}

func (p *scriptedPolicy) OnSuccess(info CallInfo) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.successes = append(p.successes, callInfoJSON(info))
}

func (p *scriptedPolicy) Decide(c RetryContext) RetryDecision {
	recorded := map[string]any{
		"operation":     string(c.Operation),
		"provider":      c.Provider,
		"provider_kind": string(c.ProviderKind),
		"attempt":       c.Attempt,
		"error":         errorProjection(c.Error),
	}
	if c.Model != "" {
		recorded["model"] = c.Model
	}
	if c.RetryAfter != nil {
		recorded["retry_after_ms"] = c.RetryAfter.Milliseconds()
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.contexts = append(p.contexts, recorded)
	if len(p.decisions) == 0 {
		return RetryDecisionStop{}
	}
	next := p.decisions[0]
	p.decisions = p.decisions[1:]
	return next
}

// recordingLimiter admits every attempt at once and records each acquire and release (spec §8.2).
type recordingLimiter struct {
	mu     sync.Mutex
	events []any
}

func (l *recordingLimiter) record(event any) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.events = append(l.events, event)
}

func (l *recordingLimiter) Acquire(_ context.Context, info CallInfo) (Permit, error) {
	l.record(map[string]any{"acquire": callInfoJSON(info)})
	return recordingPermit{limiter: l}, nil
}

type recordingPermit struct {
	limiter *recordingLimiter
}

func (p recordingPermit) Release(outcome AttemptOutcome) {
	release := map[string]any{"usage": outcome.Usage != nil}
	if outcome.HTTPStatus != nil {
		release["http_status"] = *outcome.HTTPStatus
	}
	if outcome.Error != nil {
		projected := errorProjection(outcome.Error)
		delete(projected, "retry_after_seconds")
		delete(projected, "phase")
		release["error"] = projected
	}
	if outcome.RetryAfter != nil {
		release["retry_after_ms"] = outcome.RetryAfter.Milliseconds()
	}
	p.limiter.record(map[string]any{"release": release})
}

// retryParts holds the scripted policy and recording limiter a wire scenario installed.
type retryParts struct {
	policy  *scriptedPolicy
	limiter *recordingLimiter
}

// applyRetryOptions sets client_options.retry_policy and client_options.limiter (spec §8.2).
func applyRetryOptions(co map[string]any, opts *ClientOptions) (retryParts, error) {
	var parts retryParts
	if policy, ok := jsonMap(co, "retry_policy"); ok {
		if kind, _ := jsonString(policy, "kind"); kind == "scripted" {
			parts.policy = &scriptedPolicy{}
			decisions, _ := jsonSlice(policy, "decisions")
			for _, d := range decisions {
				parts.policy.decisions = append(parts.policy.decisions, tckDecision(d))
			}
			opts.RetryPolicy = parts.policy
		} else {
			shipped, err := buildShippedPolicy(policy)
			if err != nil {
				return parts, fmt.Errorf("retry_policy: %w", err)
			}
			opts.RetryPolicy = shipped
		}
	}
	if limiter, ok := jsonMap(co, "limiter"); ok {
		kind, _ := jsonString(limiter, "kind")
		switch kind {
		case "recording":
			parts.limiter = &recordingLimiter{}
			opts.Limiter = parts.limiter
		case "aimd":
			aimd, err := NewAimdLimiter(tckAimdParams(limiter))
			if err != nil {
				return parts, fmt.Errorf("limiter: %w", err)
			}
			opts.Limiter = aimd
		default:
			return parts, fmt.Errorf("unknown limiter kind %q", kind)
		}
	}
	return parts, nil
}

// check compares expected.policy_contexts, expected.policy_successes and expected.limiter_events exactly
// (spec §8.2).
func (parts retryParts) check(exp map[string]any) error {
	if expected, ok := exp["policy_contexts"]; ok {
		if parts.policy == nil {
			return fmt.Errorf("policy_contexts without a scripted policy")
		}
		parts.policy.mu.Lock()
		got := append([]any{}, parts.policy.contexts...)
		parts.policy.mu.Unlock()
		if !jsonEqual(got, expected) {
			return fmt.Errorf("policy_contexts mismatch\ngot: %v\nexp: %v", normalizeJSON(got), normalizeJSON(expected))
		}
	}
	if expected, ok := exp["policy_successes"]; ok {
		if parts.policy == nil {
			return fmt.Errorf("policy_successes without a scripted policy")
		}
		parts.policy.mu.Lock()
		got := append([]any{}, parts.policy.successes...)
		parts.policy.mu.Unlock()
		if !jsonEqual(got, expected) {
			return fmt.Errorf("policy_successes mismatch\ngot: %v\nexp: %v", normalizeJSON(got), normalizeJSON(expected))
		}
	}
	if expected, ok := exp["limiter_events"]; ok {
		if parts.limiter == nil {
			return fmt.Errorf("limiter_events without a recording limiter")
		}
		parts.limiter.mu.Lock()
		got := append([]any{}, parts.limiter.events...)
		parts.limiter.mu.Unlock()
		if !jsonEqual(got, expected) {
			return fmt.Errorf("limiter_events mismatch\ngot: %v\nexp: %v", normalizeJSON(got), normalizeJSON(expected))
		}
	}
	return nil
}
