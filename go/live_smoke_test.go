package llmclient

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"
	"unicode/utf8"
)

const (
	smokeSystemPrompt    = "You are a concise test assistant."
	smokeToolOutput      = `{"city":"Oslo","temp_c":2,"condition":"clear"}`
	smokeNamedToolPrompt = "What time is it on the tracker? My ticket is number 1."
	smokeMaxLoopRounds   = 6
	smokePongPrompt      = "Reply with exactly the single word PONG."
	// smokeUnicodePrompt holds non-ASCII text in several scripts, an emoji, and characters JSON escapes.
	smokeUnicodePrompt = "Repeat this line exactly and write nothing else: Ærø Ωμέγα 日本語 مرحبا 🙂 \"quoted\" back\\slash"
)

var smokeUnicodeNeedles = []string{"Ærø", "日本語", "🙂"}

// smokeEmbeddingTexts are two texts that mean the same and one that does not.
var smokeEmbeddingTexts = []string{
	"The cat sleeps on the sofa.",
	"A kitten is napping on the couch.",
	"The central bank raised interest rates.",
}

func smokeCosine(a, b []float32) float64 {
	dot := func(x, y []float32) (sum float64) {
		for i := range x {
			sum += float64(x[i]) * float64(y[i])
		}
		return sum
	}
	return dot(a, b) / math.Sqrt(dot(a, a)*dot(b, b))
}

// smokeEdgeVendor is what differs between the vendors that run the edge checks.
type smokeEdgeVendor struct {
	kind ProviderKind
	// badKeyProfile and baseURLEnv are the profile id and the base URL variable of the provider
	// that holds the refused key.
	badKeyProfile string
	baseURLEnv    string
	badKey        string
	unknownModel  string
	// minTokens is the adapter's min_output_tokens: the smallest max_tokens a request may carry.
	minTokens uint32
	// samplingPreflight: the sampling values refused before the network (the API has no such
	// parameter), not sent.
	samplingPreflight []string
	// nonePreflight: reasoning none is refused before the network (Gemini: no level turns
	// thinking off).
	nonePreflight bool
	// thinkingProof is what proves that a reply's reasoning can be replayed.
	thinkingProof smokeThinkingProof
	// badKeyStatus is the status the vendor answers a refused key with.
	badKeyStatus uint16
	// unknownModelStatus is the status the vendor answers a model it does not have with.
	unknownModelStatus uint16
	// promptCache: the adapter offers prompt caching (OpenRouter: no).
	promptCache bool
	// webFetch: the provider has a web fetch of its own (OpenAI: no).
	webFetch bool
	// providerToolBlocks: the provider says what its tools did in blocks of their own
	// (OpenRouter: no).
	providerToolBlocks bool
	// cacheGuaranteed: the prompt is cached on request (Anthropic), so a second call that reads
	// nothing from the cache fails; OpenAI and Gemini cache on their own as best effort, so it is
	// reported as not_cached.
	cacheGuaranteed bool
	// reasoningOptional: the model decides whether to reason (OpenAI): one without reasoning may
	// refuse structured_reasoning and thinking_replay with a 400 (reported as refused), and a
	// thinking_replay turn 1 without reasoning is reported as not_reasoned and replayed without it.
	// Where it is false (Anthropic, Gemini), both fail.
	reasoningOptional bool
	// embeddingModel is the model of the embeddings check, empty where the provider has no
	// embeddings (Anthropic).
	embeddingModel string
	// transcriptionModel is the model of the transcription check, empty where the provider has no
	// speech to text (Anthropic).
	transcriptionModel string
	// imageModel is the model of the image check, empty where the provider makes no images (Anthropic).
	imageModel string
	// speechModel and speechVoice are the model and voice of the speech check, empty where the provider has no text to
	// speech (OpenAI, Anthropic).
	speechModel, speechVoice string
	// decisionModel is the model of the decisions check, empty where the provider has no decisions (Anthropic, Gemini).
	decisionModel string
}

// smokeThinkingProof is what a vendor returns with its reasoning that it checks again when the
// reply is replayed.
type smokeThinkingProof int

const (
	// smokeProofSignature is a thinking block's signature (Anthropic).
	smokeProofSignature smokeThinkingProof = iota
	// smokeProofEncrypted is a thinking block's encrypted content (OpenAI, and OpenRouter's
	// reasoning_details).
	smokeProofEncrypted
	// smokeProofToolSignature is a tool call's signature (Gemini's thoughtSignature on the
	// functionCall part).
	smokeProofToolSignature
)

var smokeAnthropicEdges = smokeEdgeVendor{
	kind:               ProviderKindAnthropic,
	badKeyProfile:      "smoke-anthropic-bad-key",
	baseURLEnv:         "SMOKE_ANTHROPIC_BASE_URL",
	badKey:             "sk-ant-api03-not-a-real-key",
	unknownModel:       "claude-no-such-model",
	minTokens:          1,
	samplingPreflight:  []string{"temperature", "top_p", "top_k"},
	nonePreflight:      false,
	thinkingProof:      smokeProofSignature,
	badKeyStatus:       401,
	unknownModelStatus: 404,
	promptCache:        true,
	webFetch:           true,
	providerToolBlocks: true,
	cacheGuaranteed:    true,
	reasoningOptional:  false,
}

var smokeOpenAIEdges = smokeEdgeVendor{
	kind:               ProviderKindOpenAI,
	badKeyProfile:      "smoke-openai-bad-key",
	baseURLEnv:         "SMOKE_OPENAI_BASE_URL",
	badKey:             "sk-proj-not-a-real-key",
	unknownModel:       "gpt-no-such-model",
	minTokens:          16,
	samplingPreflight:  []string{"top_k"},
	nonePreflight:      false,
	thinkingProof:      smokeProofEncrypted,
	badKeyStatus:       401,
	unknownModelStatus: 404,
	promptCache:        true,
	webFetch:           false,
	providerToolBlocks: true,
	cacheGuaranteed:    false,
	reasoningOptional:  true,
	embeddingModel:     "text-embedding-3-small",
	transcriptionModel: "gpt-transcribe",
	imageModel:         "gpt-image-2.5-flare",
	decisionModel:      "gpt-6-luna",
}

var smokeGeminiEdges = smokeEdgeVendor{
	kind:              ProviderKindGemini,
	badKeyProfile:     "smoke-gemini-bad-key",
	baseURLEnv:        "SMOKE_GEMINI_BASE_URL",
	badKey:            "AIza-not-a-real-key",
	unknownModel:      "gemini-no-such-model",
	minTokens:         1,
	samplingPreflight: nil,
	nonePreflight:     true,
	thinkingProof:     smokeProofToolSignature,
	// Gemini answers a key it does not know with 400 INVALID_ARGUMENT, not 401.
	badKeyStatus:       400,
	unknownModelStatus: 404,
	promptCache:        true,
	webFetch:           true,
	providerToolBlocks: true,
	cacheGuaranteed:    false,
	reasoningOptional:  false,
	embeddingModel:     "gemini-embedding-2",
	transcriptionModel: "gemini-transcribe-1",
	imageModel:         "gemini-3.1-flash-lite-image",
	speechModel:        "gemini-3.8-flash-lite-tts",
	speechVoice:        "Kore",
}

var smokeOpenRouterEdges = smokeEdgeVendor{
	kind:              ProviderKindOpenRouter,
	badKeyProfile:     "smoke-openrouter-bad-key",
	baseURLEnv:        "SMOKE_OPENROUTER_BASE_URL",
	badKey:            "sk-or-v1-not-a-real-key",
	unknownModel:      "openai/no-such-model",
	minTokens:         16,
	samplingPreflight: nil,
	nonePreflight:     false,
	thinkingProof:     smokeProofEncrypted,
	badKeyStatus:      401,
	// OpenRouter answers a model id it does not know with 400, not 404.
	unknownModelStatus: 400,
	promptCache:        false,
	webFetch:           true,
	providerToolBlocks: false,
	cacheGuaranteed:    false,
	reasoningOptional:  true,
	embeddingModel:     "openai/text-embedding-3-small",
	transcriptionModel: "elevenlabs/scribe-v2",
	imageModel:         "openai/gpt-image-2.5-flare",
	speechModel:        "google/gemini-3.8-flash-lite-tts",
	speechVoice:        "Kore",
	// OpenRouter's alias for the newest release of the family.
	decisionModel: "~typesafe/jev-latest",
}

// smokeEdgeVendorFor returns the edge checks of a provider kind, or nil when it has none.
func smokeEdgeVendorFor(kind ProviderKind) *smokeEdgeVendor {
	switch kind {
	case ProviderKindAnthropic:
		return &smokeAnthropicEdges
	case ProviderKindOpenAI:
		return &smokeOpenAIEdges
	case ProviderKindGemini:
		return &smokeGeminiEdges
	case ProviderKindOpenAICompatible, ProviderKindOpenRouter, ProviderKindSystemOne:
		return nil
	default:
		panic(fmt.Sprintf("unknown provider kind %q", kind))
	}
}

var smokeReasoningLevels = []struct {
	name  string
	level ReasoningEffort
}{
	{"none", ReasoningNone},
	{"minimal", ReasoningMinimal},
	{"low", ReasoningLow},
	{"medium", ReasoningMedium},
	{"high", ReasoningHigh},
}

func smokeWeatherTool() ToolDefinition {
	return ToolDefinition{
		Name:        "get_weather",
		Description: "Return the current weather for a city.",
		InputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"city": map[string]any{
					"type":        "string",
					"description": "City name",
				},
			},
			"required":             []string{"city"},
			"additionalProperties": false,
		},
	}
}

func smokeStructuredSchema() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"ok":     map[string]any{"type": "boolean"},
			"answer": map[string]any{"type": "integer"},
		},
		"required":             []string{"ok", "answer"},
		"additionalProperties": false,
	}
}

func concatTextBlocks(blocks []ContentBlock) string {
	var b strings.Builder
	for _, block := range blocks {
		if tb, ok := block.(TextBlock); ok {
			b.WriteString(tb.Text)
		}
	}
	return b.String()
}

func assertTextFinishReason(t *testing.T, targetName, check string, fr FinishReason) {
	t.Helper()
	switch v := fr.(type) {
	case FinishReasonEndTurn, FinishReasonMaxTokens, FinishReasonStopSequence:
		return
	case FinishReasonToolUse, FinishReasonPaused, FinishReasonMalformedOutput:
		t.Fatalf("%s/%s: unexpected finish_reason %q", targetName, check, v.FinishReasonKind())
	case FinishReasonFiltered:
		reason := "<nil>"
		if v.Reason != nil {
			reason = v.Reason.SafetyCategoryKind()
		}
		t.Fatalf("%s/%s: unexpected finish_reason %q (%s)", targetName, check, v.FinishReasonKind(), reason)
	default:
		t.Fatalf("%s/%s: unexpected finish_reason %#v", targetName, check, fr)
	}
}

// smokeCachePrompt is the prompt of the prompt_cache check: the same text in every language,
// longer than the vendor's minimum cacheable prompt.
func smokeCachePrompt() string {
	var b strings.Builder
	b.WriteString("Reference list for the prompt cache check.\n")
	for i := 1; i <= 80; i++ {
		fmt.Fprintf(&b, "Entry %d: alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike.\n", i)
	}
	b.WriteString("Reply with exactly the single word OK.")
	return b.String()
}

// runSmokeTarget runs the smoke checks in order against any Provider; a vendor with edge
// checks whose adapter offers prompt caching adds the prompt_cache check before list_models.
func runSmokeTarget(t *testing.T, ctx context.Context, provider Provider, targetName, model string, edges *smokeEdgeVendor) {
	t.Helper()
	r := smokeTargetRun{provider: provider, targetName: targetName, model: model, edges: edges}
	type smokeTargetCheck struct {
		name string
		run  func(*testing.T, context.Context)
	}
	checks := []smokeTargetCheck{
		{"unary_text", r.unaryText},
		{"stream_text", r.streamText},
		{"tool_roundtrip", r.toolRoundtrip},
		{"structured_output", r.structuredOutput},
	}
	if edges != nil && edges.promptCache {
		checks = append(checks, smokeTargetCheck{"prompt_cache", r.promptCache})
	}
	checks = append(checks, smokeTargetCheck{"list_models", r.listModels})
	for _, check := range checks {
		t.Run(check.name, func(t *testing.T) { check.run(t, ctx) })
		// A failed check ends the target: the calls after it would cost money and show nothing new.
		if t.Failed() {
			return
		}
	}
}

// smokeTargetRun is one target's run of the shared checks: the provider, the target and model the
// log lines name, and the vendor's edge checks (nil for a vendor without them).
type smokeTargetRun struct {
	provider          Provider
	targetName, model string
	edges             *smokeEdgeVendor
}

// textRequest is the request of unary_text and stream_text.
func (r smokeTargetRun) textRequest() LlmRequest {
	return LlmRequest{
		Model: r.model,
		Messages: []Message{
			SystemMessage(smokeSystemPrompt),
			UserMessage(smokePongPrompt),
		},
		MaxTokens: 1024,
	}
}

func (r smokeTargetRun) unaryText(t *testing.T, ctx context.Context) {
	resp, err := chatOf(t, r.provider).Dispatch(ctx, r.textRequest())
	if err != nil {
		t.Fatalf("%s/unary_text: dispatch failed: %v", r.targetName, err)
	}
	if strings.TrimSpace(resp.ModelID) == "" {
		t.Fatalf("%s/unary_text: expected non-empty ModelID", r.targetName)
	}
	text := strings.TrimSpace(concatTextBlocks(resp.Content))
	if text == "" {
		t.Fatalf("%s/unary_text: expected non-empty text response", r.targetName)
	}
	if in, out, _ := smokeTokens(resp.Usage); in == 0 || out == 0 {
		t.Fatalf("%s/unary_text: expected positive token usage, got in=%d out=%d", r.targetName, in, out)
	}
	assertTextFinishReason(t, r.targetName, "unary_text", resp.FinishReason)
	logSmokeOK(t, r.targetName, r.model, "unary_text", resp.Usage)
}

func (r smokeTargetRun) streamText(t *testing.T, ctx context.Context) {
	stream, err := chatOf(t, r.provider).DispatchStream(ctx, r.textRequest())
	if err != nil {
		t.Fatalf("%s/stream_text: dispatch stream failed: %v", r.targetName, err)
	}
	defer stream.Close()

	agg := NewStreamAggregator()
	textDeltaChunks := 0
	for chunk, err := range stream.All() {
		if err != nil {
			t.Fatalf("%s/stream_text: stream error: %v", r.targetName, err)
		}
		if _, ok := chunk.(TextDeltaChunk); ok {
			textDeltaChunks++
		}
		if err := agg.Push(chunk); err != nil {
			t.Fatalf("%s/stream_text: aggregator push failed: %v", r.targetName, err)
		}
	}
	if err := stream.Close(); err != nil {
		t.Fatalf("%s/stream_text: stream close failed: %v", r.targetName, err)
	}

	resp, err := agg.Finalize()
	if err != nil {
		t.Fatalf("%s/stream_text: aggregator finalize failed: %v", r.targetName, err)
	}
	if textDeltaChunks < 1 {
		t.Fatalf("%s/stream_text: expected >= 1 TextDeltaChunk, got %d", r.targetName, textDeltaChunks)
	}
	if strings.TrimSpace(resp.ModelID) == "" {
		t.Fatalf("%s/stream_text: expected non-empty ModelID", r.targetName)
	}
	text := strings.TrimSpace(concatTextBlocks(resp.Content))
	if text == "" {
		t.Fatalf("%s/stream_text: expected non-empty text response", r.targetName)
	}
	assertTextFinishReason(t, r.targetName, "stream_text", resp.FinishReason)
	logSmokeOK(t, r.targetName, r.model, "stream_text", resp.Usage)
}

func (r smokeTargetRun) toolRoundtrip(t *testing.T, ctx context.Context) {
	getWeather := smokeWeatherTool()
	turn1Req := LlmRequest{
		Model: r.model,
		Messages: []Message{
			SystemMessage(smokeSystemPrompt),
			UserMessage("Use the get_weather tool to check the weather in Oslo."),
		},
		MaxTokens: 1024,
		Tools:     []ToolDefinition{getWeather},
		// Auto, not forced: some models (Claude Opus 5.5, Fable 5.2) refuse a forced tool choice, and the prompt asks for the tool.
		ToolChoice: ToolChoiceAuto{},
	}
	turn1Resp, err := chatOf(t, r.provider).Dispatch(ctx, turn1Req)
	if err != nil {
		t.Fatalf("%s/tool_roundtrip: turn 1 dispatch failed: %v", r.targetName, err)
	}

	var toolUses []ToolUseBlock
	for _, block := range turn1Resp.Content {
		if tu, ok := block.(ToolUseBlock); ok {
			toolUses = append(toolUses, tu)
		}
	}
	if len(toolUses) == 0 {
		t.Fatalf("%s/tool_roundtrip: turn 1 returned no ToolUseBlock", r.targetName)
	}
	matchedWeather := false
	for _, tu := range toolUses {
		if strings.TrimSpace(tu.ID) == "" {
			t.Fatalf("%s/tool_roundtrip: ToolUseBlock has empty ID", r.targetName)
		}
		if tu.Input == nil {
			t.Fatalf("%s/tool_roundtrip: ToolUseBlock %q has nil Input", r.targetName, tu.ID)
		}
		if tu.Name == "get_weather" {
			matchedWeather = true
		}
	}
	if !matchedWeather {
		t.Fatalf("%s/tool_roundtrip: turn 1 did not invoke get_weather", r.targetName)
	}

	toolResults := make([]ContentBlock, 0, len(toolUses))
	for _, tu := range toolUses {
		toolResults = append(toolResults, ToolResultBlock{
			ToolUseID: tu.ID,
			Output:    smokeToolOutput,
			IsError:   false,
		})
	}

	turn2Req := LlmRequest{
		Model: r.model,
		Messages: []Message{
			SystemMessage(smokeSystemPrompt),
			UserMessage("Use the get_weather tool to check the weather in Oslo."),
			{Role: RoleAssistant, Content: turn1Resp.Content},
			{Role: RoleUser, Content: toolResults},
		},
		MaxTokens:  1024,
		Tools:      []ToolDefinition{getWeather},
		ToolChoice: ToolChoiceNone{},
	}
	turn2Resp, err := chatOf(t, r.provider).Dispatch(ctx, turn2Req)
	if err != nil {
		t.Fatalf("%s/tool_roundtrip: turn 2 dispatch failed: %v", r.targetName, err)
	}
	text := strings.TrimSpace(concatTextBlocks(turn2Resp.Content))
	if text == "" {
		t.Fatalf("%s/tool_roundtrip: turn 2 returned empty text", r.targetName)
	}
	assertTextFinishReason(t, r.targetName, "tool_roundtrip", turn2Resp.FinishReason)
	logSmokeOK(t, r.targetName, r.model, "tool_roundtrip", turn1Resp.Usage, turn2Resp.Usage)
}

func (r smokeTargetRun) structuredOutput(t *testing.T, ctx context.Context) {
	req := LlmRequest{
		Model: r.model,
		Messages: []Message{
			SystemMessage(smokeSystemPrompt),
			UserMessage("Return JSON with ok set to true and answer set to 42."),
		},
		MaxTokens: 1024,
		ResponseFormat: ResponseFormatJSONSchema{
			Name:   "smoke_answer",
			Schema: smokeStructuredSchema(),
		},
	}
	resp, err := chatOf(t, r.provider).Dispatch(ctx, req)
	if err != nil {
		t.Fatalf("%s/structured_output: dispatch failed: %v", r.targetName, err)
	}
	rawText := strings.TrimSpace(concatTextBlocks(resp.Content))
	if rawText == "" {
		t.Fatalf("%s/structured_output: expected non-empty JSON text", r.targetName)
	}

	dec := json.NewDecoder(strings.NewReader(rawText))
	dec.UseNumber()
	var obj map[string]any
	if err := dec.Decode(&obj); err != nil {
		t.Fatalf("%s/structured_output: response %q is not a JSON object: %v", r.targetName, rawText, err)
	}
	if obj == nil {
		t.Fatalf("%s/structured_output: response %q decoded to nil JSON object", r.targetName, rawText)
	}
	var trailing any
	if dec.Decode(&trailing) != io.EOF {
		t.Fatalf("%s/structured_output: unexpected trailing tokens in %q", r.targetName, rawText)
	}
	okVal, okIsBool := obj["ok"].(bool)
	if !okIsBool || !okVal {
		t.Fatalf("%s/structured_output: expected ok=true, got %#v in %q", r.targetName, obj["ok"], rawText)
	}
	numVal, answerIsNum := obj["answer"].(json.Number)
	if !answerIsNum {
		t.Fatalf("%s/structured_output: expected numeric answer=42, got %#v in %q", r.targetName, obj["answer"], rawText)
	}
	intVal, err := numVal.Int64()
	if err != nil || intVal != 42 {
		t.Fatalf("%s/structured_output: expected answer=42, got %q in %q", r.targetName, numVal.String(), rawText)
	}
	logSmokeOK(t, r.targetName, r.model, "structured_output", resp.Usage)
}

// prompt_cache, for anthropic (whose wire the flag changes), openai and gemini (which cache a
// long prompt on their own). The same request twice; the second reads what the first cached.
// OpenAI and Gemini cache as best effort, so a second call that reads nothing is reported as
// not_cached there.
func (r smokeTargetRun) promptCache(t *testing.T, ctx context.Context) {
	req := LlmRequest{
		Model:         r.model,
		Messages:      []Message{SystemMessage(smokeSystemPrompt), UserMessage(smokeCachePrompt())},
		MaxTokens:     16,
		PromptCaching: true,
	}
	first, err := chatOf(t, r.provider).Dispatch(ctx, req)
	if err != nil {
		t.Fatalf("%s/prompt_cache: call 1 failed: %v", r.targetName, err)
	}
	second, err := chatOf(t, r.provider).Dispatch(ctx, req)
	if err != nil {
		t.Fatalf("%s/prompt_cache: call 2 failed: %v", r.targetName, err)
	}
	// A run just before this one may have written the cache that call 1 then reads.
	_, _, firstRead := smokeTokens(first.Usage)
	wrote := first.Usage != nil && first.Usage.CacheWriteTokens != nil && *first.Usage.CacheWriteTokens > 0
	if r.edges.cacheGuaranteed && firstRead == 0 && !wrote {
		t.Fatalf("%s/prompt_cache: expected cache_write_tokens or cached_tokens > 0 on call 1", r.targetName)
	}
	input, _, cached := smokeTokens(second.Usage)
	if (cached == 0 && r.edges.cacheGuaranteed) || cached > input {
		t.Fatalf("%s/prompt_cache: expected 0 < cached_tokens <= input_tokens on call 2, got cached=%d input=%d",
			r.targetName, cached, input)
	}
	notCached := ""
	if cached == 0 {
		notCached = " not_cached"
	}
	in, out, read := smokeTokens(first.Usage, second.Usage)
	t.Logf("[smoke] target=%s model=%s check=prompt_cache ok input_tokens=%d output_tokens=%d cached_tokens=%d%s",
		r.targetName, r.model, in, out, read, notCached)
}

func (r smokeTargetRun) listModels(t *testing.T, ctx context.Context) {
	models, err := r.provider.ListModels(ctx)
	if err != nil {
		t.Fatalf("%s/list_models: failed: %v", r.targetName, err)
	}
	if len(models) == 0 {
		t.Fatalf("%s/list_models: returned no models", r.targetName)
	}
	for _, info := range models {
		if strings.TrimSpace(info.ID) == "" {
			t.Fatalf("%s/list_models: returned an empty id", r.targetName)
		}
	}
	publishes := slices.Contains([]string{"anthropic", "gemini", "openrouter"}, r.targetName)
	if publishes && !slices.ContainsFunc(models, func(m ModelInfo) bool { return m.ContextWindow != nil }) {
		t.Fatalf("%s/list_models: returned no published context window", r.targetName)
	}
	t.Logf("[smoke] target=%s model=%s check=list_models ok models=%d", r.targetName, r.model, len(models))
}

// smokeTokens is the totals of the counts that the usages report.
func smokeTokens(usages ...*TokenUsage) (in, out, cached uint64) {
	for _, u := range usages {
		if u == nil {
			continue
		}
		for total, count := range map[*uint64]*uint64{&in: u.InputTokens, &out: u.OutputTokens, &cached: u.CachedTokens} {
			if count != nil {
				*total += *count
			}
		}
	}
	return in, out, cached
}

// logSmokeOK reports a passed check with the tokens of its calls, in the line every runner prints.
func logSmokeOK(t *testing.T, targetName, model, check string, usages ...*TokenUsage) {
	t.Helper()
	in, out, _ := smokeTokens(usages...)
	t.Logf("[smoke] target=%s model=%s check=%s ok input_tokens=%d output_tokens=%d", targetName, model, check, in, out)
}

// smokeRetryReporter prints one line per attempt the retry policy retried, so a run shows how it
// rode out a busy vendor. It holds no mutable state and t.Logf is safe for concurrent use, so
// concurrent calls may share it.
type smokeRetryReporter struct {
	t      *testing.T
	target string
}

func (r smokeRetryReporter) OnAttemptEnd(_ context.Context, event AttemptEndEvent) {
	status := "none"
	if event.HTTPStatus != nil {
		status = fmt.Sprint(*event.HTTPStatus)
	}
	retry := ""
	if event.Retry != nil {
		// RetrySource's values are the wire names retry_after and backoff.
		retry = fmt.Sprintf(" delay_ms=%d source=%s", event.Retry.DelayMs, event.Retry.Source)
	}
	r.t.Logf("[smoke] attempt target=%s attempt=%d status=%s duration_ms=%d%s",
		r.target, event.Attempt, status, event.DurationMs, retry)
}

func (r smokeRetryReporter) OnCallEnd(_ context.Context, event CallEndEvent) {
	r.t.Logf("[smoke] call target=%s operation=%s outcome=%s attempts=%d duration_ms=%d",
		r.target, event.Operation, event.Outcome, event.Attempts, event.DurationMs)
}

// smokeClientOptions is what a smoke target runs with: ResilientRetry with its defaults, as a caller
// that wants to ride out a busy vendor would choose, and an observer that reports each retry.
func smokeClientOptions(t *testing.T, target string) ClientOptions {
	t.Helper()
	policy, err := NewResilientRetry(DefaultRetryParams(), DefaultMaxElapsed, DefaultRetryBudgetParams())
	if err != nil {
		t.Fatalf("NewResilientRetry: %v", err)
	}
	options := DefaultClientOptions()
	options.RetryPolicy = policy
	options.Observer = smokeRetryReporter{t: t, target: target}
	return options
}

// ---------------------------------------------------------------------------------------------
// Edge checks (Anthropic, OpenAI, Gemini and OpenRouter): every request feature the adapter maps,
// run live once per language after the shared checks. recorded keeps the replies of requests built
// from fixed inputs; direct serves the calls whose request carries an earlier reply (or a stream),
// and badKey holds a credential the vendor refuses.

// newSmokeBadKeyProvider builds a provider of the vendor's kind with a key the vendor refuses,
// for the error_bad_key check; the caller closes it.
func newSmokeBadKeyProvider(t *testing.T, vendor *smokeEdgeVendor, baseURL string) Provider {
	t.Helper()
	params := ProviderProfileParams{ID: vendor.badKeyProfile, Kind: vendor.kind}
	if baseURL != "" {
		u := baseURL
		params.BaseURL = &u
	}
	profile, err := NewProviderProfile(params)
	if err != nil {
		t.Fatalf("bad-key profile: %v", err)
	}
	cred, err := NewAPIKeyCredential(vendor.badKey)
	if err != nil {
		t.Fatalf("bad-key credential: %v", err)
	}
	// The provider owns its own copy of the key, so the credential is closed at once.
	defer cred.Close()
	provider, err := CreateProvider(profile, cred, DefaultClientOptions())
	if err != nil {
		t.Fatalf("bad-key provider: %v", err)
	}
	return provider
}

// smokeProviderError returns err as an LlmProviderError, or nil when it is not one.
func smokeProviderError(err error) *LlmProviderError {
	var pe *LlmProviderError
	if errors.As(err, &pe) {
		return pe
	}
	return nil
}

// smokeRefusedByModel reports a 400 saying the model does not accept a request feature: the
// vendor's choice per model, reported as refused_by_model rather than failed.
func smokeRefusedByModel(err error) bool {
	pe := smokeProviderError(err)
	if pe == nil || pe.Kind != ErrKindStatus {
		return false
	}
	// OpenRouter, for a model none of whose hosts takes the input.
	if pe.Status == 404 {
		return strings.Contains(pe.Message, "No endpoints found that support")
	}
	if pe.Status != 400 {
		return false
	}
	m := strings.ToLower(pe.Message)
	return strings.Contains(m, "not supported") ||
		strings.Contains(m, "does not support") ||
		strings.Contains(m, "deprecated") ||
		strings.Contains(m, "cannot be disabled")
}

// isSmokeStatus reports whether err is the status error with the given HTTP status.
func isSmokeStatus(err error, status uint16) bool {
	pe := smokeProviderError(err)
	return pe != nil && pe.Kind == ErrKindStatus && pe.Status == status
}

// logSmokeParams reports a check that sends one request per parameter value: which were accepted
// (:ok), refused by the model (:refused) or refused before the network (:preflight).
func logSmokeParams(t *testing.T, targetName, model, check string, usages []*TokenUsage, seen []string) {
	t.Helper()
	in, out, _ := smokeTokens(usages...)
	t.Logf("[smoke] target=%s model=%s check=%s ok input_tokens=%d output_tokens=%d %s",
		targetName, model, check, in, out, strings.Join(seen, ","))
}

func logSmokeRefused(t *testing.T, targetName, model, check string, err error) {
	t.Helper()
	t.Logf("[smoke] target=%s model=%s check=%s ok refused_by_model (%v)", targetName, model, check, err)
}

// smokeToolDoc is tck/smoke-tools.json: a tool list as an MCP server returns it, a task, and the
// results.
type smokeToolDoc struct {
	Task  string `json:"task"`
	Tools []struct {
		Name        string         `json:"name"`
		Description string         `json:"description"`
		InputSchema map[string]any `json:"inputSchema"`
	} `json:"tools"`
	Results []struct {
		Name    string       `json:"name"`
		ID      *json.Number `json:"id"`
		Text    string       `json:"text"`
		IsError bool         `json:"isError"`
	} `json:"results"`
}

func readSmokeTools(t *testing.T) smokeToolDoc {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(repoRoot(t), "tck", "smoke-tools.json"))
	if err != nil {
		t.Fatal(err)
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	var doc smokeToolDoc
	if err := dec.Decode(&doc); err != nil {
		t.Fatal(err)
	}
	return doc
}

// smokeMediaDoc is tck/smoke-media.json: a question about an image and a PDF, and what the answer
// names.
type smokeMediaDoc struct {
	Question string `json:"question"`
	Image    struct {
		MediaType string `json:"media_type"`
		Data      string `json:"data"`
	} `json:"image"`
	Document struct {
		MediaType string `json:"media_type"`
		Data      string `json:"data"`
		Filename  string `json:"filename"`
	} `json:"document"`
	Recording struct {
		MediaType string `json:"media_type"`
		Data      string `json:"data"`
		Language  string `json:"language"`
		Term      string `json:"term"`
		Says      string `json:"says"`
	} `json:"recording"`
	ImagePrompt        string         `json:"image_prompt"`
	ImageEditPrompt    string         `json:"image_edit_prompt"`
	SpeechInput        string         `json:"speech_input"`
	AnswerContains     []string       `json:"answer_contains"`
	ScreenQuestion     string         `json:"screen_question"`
	ToolQuestion       string         `json:"tool_question"`
	Tool               ToolDefinition `json:"tool"`
	ToolAnswerContains []string       `json:"tool_answer_contains"`
}

func readSmokeMedia(t *testing.T) smokeMediaDoc {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(repoRoot(t), "tck", "smoke-media.json"))
	if err != nil {
		t.Fatal(err)
	}
	var doc smokeMediaDoc
	if err := json.Unmarshal(data, &doc); err != nil {
		t.Fatal(err)
	}
	return doc
}

func (d smokeToolDoc) definitions() []ToolDefinition {
	defs := make([]ToolDefinition, 0, len(d.Tools))
	for _, tool := range d.Tools {
		defs = append(defs, ToolDefinition{Name: tool.Name, Description: tool.Description, InputSchema: tool.InputSchema})
	}
	return defs
}

// result is the first scripted result for the tool, with the id the call asks for if it names one.
func (d smokeToolDoc) result(call ToolUseBlock) ToolResultBlock {
	for _, r := range d.Results {
		if r.Name == call.Name && (r.ID == nil || fmt.Sprint(call.Input["id"]) == r.ID.String()) {
			return ToolResultBlock{ToolUseID: call.ID, Output: r.Text, IsError: r.IsError}
		}
	}
	return ToolResultBlock{ToolUseID: call.ID, Output: "Unknown tool", IsError: true}
}

func smokeWeatherRequest(model, prompt string, maxTokens uint32) LlmRequest {
	return LlmRequest{
		Model:     model,
		Messages:  []Message{SystemMessage(smokeSystemPrompt), UserMessage(prompt)},
		MaxTokens: maxTokens,
		Tools:     []ToolDefinition{smokeWeatherTool()},
	}
}

func smokeIsToolUseFinish(fr FinishReason) bool {
	_, ok := fr.(FinishReasonToolUse)
	return ok
}

// smokeStreamCollect streams req, aggregates the chunks and returns the reply with the chunk kinds
// the edge checks look for, in the order they arrived.
func smokeStreamCollect(ctx context.Context, chat Chat, req LlmRequest) (*LlmResponse, []string, error) {
	stream, err := chat.DispatchStream(ctx, req)
	if err != nil {
		return nil, nil, err
	}
	defer stream.Close()
	agg := NewStreamAggregator()
	var seen []string
	for chunk, err := range stream.All() {
		if err != nil {
			return nil, nil, err
		}
		switch c := chunk.(type) {
		case ThinkingDeltaChunk:
			seen = append(seen, "thinking_delta")
		case ThinkingSignatureChunk:
			seen = append(seen, "thinking_signature")
		case ThinkingEncryptedChunk:
			seen = append(seen, "thinking_encrypted")
		case ToolUseStartChunk:
			seen = append(seen, "tool_use_start")
		case ToolUseDeltaChunk:
			seen = append(seen, "tool_use_delta")
		case ToolUseSignatureChunk:
			seen = append(seen, "tool_use_signature")
		case TextDeltaChunk, TextSignatureChunk, TextStopChunk, ThinkingStopChunk, CitationChunk, ProviderToolChunk,
			RedactedThinkingChunk, ToolUseStopChunk, MessageDeltaChunk, ModelIDChunk, UpstreamRouteChunk:
		default:
			return nil, nil, NewParseError(fmt.Sprintf("unknown streaming chunk %#v", c))
		}
		if err := agg.Push(chunk); err != nil {
			return nil, nil, NewParseError("aggregator: " + err.Error())
		}
	}
	resp, err := agg.Finalize()
	if err != nil {
		return nil, nil, NewParseError("aggregator: " + err.Error())
	}
	return resp, seen, nil
}

// smokeDecodeAnswer reports whether text is exactly one JSON object with ok true and answer 42.
func smokeDecodeAnswer(text string) error {
	dec := json.NewDecoder(strings.NewReader(text))
	dec.UseNumber()
	var obj map[string]any
	if err := dec.Decode(&obj); err != nil {
		return fmt.Errorf("reply is not JSON: %w", err)
	}
	var trailing any
	if dec.Decode(&trailing) != io.EOF {
		return fmt.Errorf("unexpected trailing tokens in %q", text)
	}
	okVal, _ := obj["ok"].(bool)
	num, _ := obj["answer"].(json.Number)
	answer, numErr := num.Int64()
	if !okVal || numErr != nil || answer != 42 {
		return fmt.Errorf("unexpected JSON %s", text)
	}
	return nil
}

// smokeEdgeRun is one target's edge run: the vendor, its three providers (recorded keeps the replies of
// requests built from fixed inputs, direct serves the calls whose request carries an earlier reply or a stream,
// badKey holds a credential the vendor refuses), and the target and model the log lines name.
type smokeEdgeRun struct {
	vendor                   *smokeEdgeVendor
	recorded, direct, badKey Provider
	targetName, model        string
}

// runSmokeEdges runs the vendor's edge checks in order; a failed check ends the run.
func runSmokeEdges(t *testing.T, ctx context.Context, r smokeEdgeRun) {
	t.Helper()
	checks := []struct {
		name string
		run  func(*testing.T, context.Context)
	}{
		{"unicode", r.unicode},
		{"reasoning", r.reasoning},
		{"max_tokens", r.maxTokens},
		{"sampling", r.sampling},
		{"structured_reasoning", r.structuredReasoning},
		{"tool_choice_required", r.toolChoiceRequired},
		{"tool_choice_named", r.toolChoiceNamed},
		{"parallel_tools", r.parallelTools},
		{"stream_tool", r.streamTool},
		{"tool_loop", r.toolLoop},
		{"media_input", r.mediaInput},
		{"tool_media", r.toolMedia},
		{"web_search", r.webSearch},
		{"web_fetch", r.webFetch},
		{"code_execution", r.codeExecution},
		{"computer_use", r.computerUse},
		{"mcp", r.mcp},
		{"tool_search", r.toolSearch},
		{"thinking_replay", r.thinkingReplay},
		{"cancel_stream", r.cancelStream},
		{"embeddings", r.embeddings},
		{"transcription", r.transcription},
		{"image", r.image},
		{"speech", r.speech},
		{"speech_stream", r.speechStream},
		{"decisions", r.decisions},
		{"error_unknown_model", r.errorUnknownModel},
		{"error_bad_key", r.errorBadKey},
	}
	for _, check := range checks {
		t.Run(check.name, func(t *testing.T) { check.run(t, ctx) })
		// A failed check ends the target: the calls after it would cost money and show nothing new.
		if t.Failed() {
			return
		}
	}
}

// unicode: non-ASCII and escaped characters out and back.
func (r smokeEdgeRun) unicode(t *testing.T, ctx context.Context) {
	req := LlmRequest{
		Model:    r.model,
		Messages: []Message{SystemMessage(smokeSystemPrompt), UserMessage(smokeUnicodePrompt)},
		// Room for a model that reasons by default before it answers.
		MaxTokens: 1024,
	}
	resp, err := chatOf(t, r.recorded).Dispatch(ctx, req)
	if err != nil {
		t.Fatalf("%s/unicode: dispatch failed: %v", r.targetName, err)
	}
	text := concatTextBlocks(resp.Content)
	for _, needle := range smokeUnicodeNeedles {
		if !strings.Contains(text, needle) {
			t.Fatalf("%s/unicode: reply lacks %q: %q", r.targetName, needle, text)
		}
	}
	logSmokeOK(t, r.targetName, r.model, "unicode", resp.Usage)
}

// reasoning: every level, one call each; none sends thinking disabled, so its reply holds
// no thinking (Gemini refuses none before the network). A model may refuse any level.
func (r smokeEdgeRun) reasoning(t *testing.T, ctx context.Context) {
	var usages []*TokenUsage
	var seen []string
	for _, lv := range smokeReasoningLevels {
		level := lv.level
		req := LlmRequest{
			Model:     r.model,
			Messages:  []Message{SystemMessage(smokeSystemPrompt), UserMessage(smokePongPrompt)},
			MaxTokens: 256,
			Reasoning: &level,
		}
		resp, err := chatOf(t, r.recorded).Dispatch(ctx, req)
		if level == ReasoningNone && r.vendor.nonePreflight {
			if pe := smokeProviderError(err); pe == nil || pe.Kind != ErrKindConfiguration {
				t.Fatalf("%s/reasoning: %s expected a configuration refusal, got %#v, %v", r.targetName, lv.name, resp, err)
			}
			seen = append(seen, lv.name+":preflight")
			continue
		}
		switch {
		case err == nil:
			if level == ReasoningNone && smokeHasThinking(resp.Content) {
				t.Fatalf("%s/reasoning: none returned thinking", r.targetName)
			}
			seen = append(seen, lv.name+":ok")
			usages = append(usages, resp.Usage)
		case smokeRefusedByModel(err):
			seen = append(seen, lv.name+":refused")
		default:
			t.Fatalf("%s/reasoning: %s dispatch failed: %v", r.targetName, lv.name, err)
		}
	}
	logSmokeParams(t, r.targetName, r.model, "reasoning", usages, seen)
}

// max_tokens: a reply cut at the caller's limit finishes as max_tokens.
func (r smokeEdgeRun) maxTokens(t *testing.T, ctx context.Context) {
	req := LlmRequest{
		Model:     r.model,
		Messages:  []Message{SystemMessage(smokeSystemPrompt), UserMessage("Count from 1 to 50, separated by spaces.")},
		MaxTokens: r.vendor.minTokens,
	}
	resp, err := chatOf(t, r.recorded).Dispatch(ctx, req)
	if err != nil {
		t.Fatalf("%s/max_tokens: dispatch failed: %v", r.targetName, err)
	}
	if _, ok := resp.FinishReason.(FinishReasonMaxTokens); !ok {
		t.Fatalf("%s/max_tokens: expected finish_reason max_tokens, got %#v", r.targetName, resp.FinishReason)
	}
	logSmokeOK(t, r.targetName, r.model, "max_tokens", resp.Usage)
}

// sampling: temperature, top_p and top_k, one call each; a model may refuse any of them.
func (r smokeEdgeRun) sampling(t *testing.T, ctx context.Context) {
	temperature, topP, topK := 0.5, 0.9, uint32(1)
	variants := []struct {
		name     string
		sampling Sampling
	}{
		{"temperature", Sampling{Temperature: &temperature}},
		{"top_p", Sampling{TopP: &topP}},
		{"top_k", Sampling{TopK: &topK}},
	}
	var usages []*TokenUsage
	var seen []string
	for _, v := range variants {
		preflight := slices.Contains(r.vendor.samplingPreflight, v.name)
		req := LlmRequest{
			Model:     r.model,
			Messages:  []Message{SystemMessage(smokeSystemPrompt), UserMessage(smokePongPrompt)},
			MaxTokens: 1024, // a thinking model spends output tokens on thoughts first
			Sampling:  v.sampling,
		}
		resp, err := chatOf(t, r.recorded).Dispatch(ctx, req)
		if preflight {
			if pe := smokeProviderError(err); pe == nil || pe.Kind != ErrKindConfiguration {
				t.Fatalf("%s/sampling: %s expected a configuration refusal, got %#v, %v", r.targetName, v.name, resp, err)
			}
			seen = append(seen, v.name+":preflight")
			continue
		}
		switch {
		case err == nil && strings.TrimSpace(concatTextBlocks(resp.Content)) != "":
			seen = append(seen, v.name+":ok")
			usages = append(usages, resp.Usage)
		case err == nil:
			t.Fatalf("%s/sampling: %s returned empty text", r.targetName, v.name)
		case smokeRefusedByModel(err):
			seen = append(seen, v.name+":refused")
		default:
			t.Fatalf("%s/sampling: %s dispatch failed: %v", r.targetName, v.name, err)
		}
	}
	logSmokeParams(t, r.targetName, r.model, "sampling", usages, seen)
}

// structured_reasoning: a JSON schema together with adaptive thinking, one output_config.
func (r smokeEdgeRun) structuredReasoning(t *testing.T, ctx context.Context) {
	low := ReasoningLow
	req := LlmRequest{
		Model:     r.model,
		Messages:  []Message{SystemMessage(smokeSystemPrompt), UserMessage("Return JSON with ok set to true and answer set to 42.")},
		MaxTokens: 2048,
		Reasoning: &low,
		ResponseFormat: ResponseFormatJSONSchema{
			Name:   "smoke_answer",
			Schema: smokeStructuredSchema(),
		},
	}
	resp, err := chatOf(t, r.recorded).Dispatch(ctx, req)
	if r.vendor.reasoningOptional && smokeRefusedByModel(err) {
		logSmokeRefused(t, r.targetName, r.model, "structured_reasoning", err)
		return
	}
	if err != nil {
		t.Fatalf("%s/structured_reasoning: dispatch failed: %v", r.targetName, err)
	}
	if err := smokeDecodeAnswer(strings.TrimSpace(concatTextBlocks(resp.Content))); err != nil {
		t.Fatalf("%s/structured_reasoning: %v", r.targetName, err)
	}
	logSmokeOK(t, r.targetName, r.model, "structured_reasoning", resp.Usage)
}

// tool_choice_required: the model must call a tool.
func (r smokeEdgeRun) toolChoiceRequired(t *testing.T, ctx context.Context) {
	req := smokeWeatherRequest(r.model, "What is the weather in Oslo right now?", 256)
	req.ToolChoice = ToolChoiceRequired{}
	resp, err := chatOf(t, r.recorded).Dispatch(ctx, req)
	if smokeRefusedByModel(err) {
		logSmokeRefused(t, r.targetName, r.model, "tool_choice_required", err)
		return
	}
	if err != nil {
		t.Fatalf("%s/tool_choice_required: dispatch failed: %v", r.targetName, err)
	}
	if len(resp.ToolUses()) == 0 || !smokeIsToolUseFinish(resp.FinishReason) {
		t.Fatalf("%s/tool_choice_required: returned no tool call", r.targetName)
	}
	logSmokeOK(t, r.targetName, r.model, "tool_choice_required", resp.Usage)
}

// tool_choice_named: the model must call the named tool, though the question asks for another.
func (r smokeEdgeRun) toolChoiceNamed(t *testing.T, ctx context.Context) {
	resp, err := chatOf(t, r.recorded).Dispatch(ctx, LlmRequest{
		Model:      r.model,
		Messages:   []Message{SystemMessage(smokeSystemPrompt), UserMessage(smokeNamedToolPrompt)},
		MaxTokens:  1024,
		Tools:      readSmokeTools(t).definitions(),
		ToolChoice: ToolChoiceTool{Name: "get-ticket"},
	})
	if smokeRefusedByModel(err) {
		logSmokeRefused(t, r.targetName, r.model, "tool_choice_named", err)
		return
	}
	if err != nil {
		t.Fatalf("%s/tool_choice_named: dispatch failed: %v", r.targetName, err)
	}
	calls := resp.ToolUses()
	named := func(call ToolUseBlock) bool { return call.Name == "get-ticket" }
	if !slices.ContainsFunc(calls, named) || !smokeIsToolUseFinish(resp.FinishReason) {
		t.Fatalf("%s/tool_choice_named: expected a get-ticket call, got %+v", r.targetName, calls)
	}
	logSmokeOK(t, r.targetName, r.model, "tool_choice_named", resp.Usage)
}

// parallel_tools: two tool calls in one reply, answered in one message with one result and
// one error result.
func (r smokeEdgeRun) parallelTools(t *testing.T, ctx context.Context) {
	turn1 := smokeWeatherRequest(r.model,
		"Get the current weather for Oslo and for Bergen. Call get_weather once for each city, both calls in this one reply.",
		512)
	turn1.ToolChoice = ToolChoiceAuto{}
	turn1Resp, err := chatOf(t, r.recorded).Dispatch(ctx, turn1)
	if err != nil {
		t.Fatalf("%s/parallel_tools: turn 1 failed: %v", r.targetName, err)
	}
	calls := turn1Resp.ToolUses()
	if len(calls) < 2 || calls[0].ID == calls[1].ID {
		t.Fatalf("%s/parallel_tools: expected two tool calls with distinct ids, got %d", r.targetName, len(calls))
	}
	results := []ToolResultBlock{{ToolUseID: calls[0].ID, Output: smokeToolOutput}}
	for _, call := range calls[1:] {
		results = append(results, ToolResultBlock{ToolUseID: call.ID, Output: "weather service unavailable", IsError: true})
	}
	resultsMsg, err := ToolResultsMessage(results...)
	if err != nil {
		t.Fatalf("%s/parallel_tools: %v", r.targetName, err)
	}
	messages := append(append([]Message{}, turn1.Messages...), turn1Resp.ToAssistantMessage(), resultsMsg)
	turn2 := LlmRequest{
		Model:    r.model,
		Messages: messages,
		// Room for a model that reasons by default before it answers.
		MaxTokens:  1024,
		Tools:      []ToolDefinition{smokeWeatherTool()},
		ToolChoice: ToolChoiceNone{},
	}
	turn2Resp, err := chatOf(t, r.direct).Dispatch(ctx, turn2)
	if err != nil {
		t.Fatalf("%s/parallel_tools: turn 2 failed: %v", r.targetName, err)
	}
	if strings.TrimSpace(concatTextBlocks(turn2Resp.Content)) == "" {
		t.Fatalf("%s/parallel_tools: turn 2 returned no final text", r.targetName)
	}
	assertTextFinishReason(t, r.targetName, "parallel_tools", turn2Resp.FinishReason)
	logSmokeOK(t, r.targetName, r.model, "parallel_tools", turn1Resp.Usage, turn2Resp.Usage)
}

// stream_tool: a tool call whose arguments arrive as deltas.
func (r smokeEdgeRun) streamTool(t *testing.T, ctx context.Context) {
	req := smokeWeatherRequest(r.model, "What is the weather in Oslo right now? Use the tool.", 256)
	req.ToolChoice = ToolChoiceAuto{}
	resp, seen, err := smokeStreamCollect(ctx, chatOf(t, r.direct), req)
	if err != nil {
		t.Fatalf("%s/stream_tool: stream failed: %v", r.targetName, err)
	}
	city := ""
	if calls := resp.ToolUses(); len(calls) > 0 {
		city, _ = calls[0].Input["city"].(string)
	}
	if !slices.Contains(seen, "tool_use_start") || !slices.Contains(seen, "tool_use_delta") || city == "" {
		t.Fatalf("%s/stream_tool: expected a streamed get_weather call with a city, saw %v", r.targetName, seen)
	}
	if !smokeIsToolUseFinish(resp.FinishReason) {
		t.Fatalf("%s/stream_tool: unexpected finish_reason %#v", r.targetName, resp.FinishReason)
	}
	logSmokeOK(t, r.targetName, r.model, "stream_tool", resp.Usage)
}

// tool_loop: streamed rounds over several tools, one of them without arguments, with a failed
// result among them, until the model answers.
func (r smokeEdgeRun) toolLoop(t *testing.T, ctx context.Context) {
	doc := readSmokeTools(t)
	messages := []Message{SystemMessage(smokeSystemPrompt), UserMessage(doc.Task)}
	called := map[string]bool{}
	failed := 0
	var usages []*TokenUsage
	var answer *LlmResponse
	for answer == nil {
		if len(usages) == smokeMaxLoopRounds {
			t.Fatalf("%s/tool_loop: no answer after %d rounds", r.targetName, smokeMaxLoopRounds)
		}
		resp, _, err := smokeStreamCollect(ctx, chatOf(t, r.direct), LlmRequest{
			Model:      r.model,
			Messages:   messages,
			MaxTokens:  4096,
			Tools:      doc.definitions(),
			ToolChoice: ToolChoiceAuto{},
		})
		if err != nil {
			t.Fatalf("%s/tool_loop: round %d failed: %v", r.targetName, len(usages)+1, err)
		}
		usages = append(usages, resp.Usage)
		calls := resp.ToolUses()
		if len(calls) == 0 {
			answer = resp
			continue
		}
		var results []ToolResultBlock
		for _, call := range calls {
			result := doc.result(call)
			called[call.Name] = true
			if result.IsError {
				failed++
			}
			results = append(results, result)
		}
		resultMessage, err := ToolResultsMessage(results...)
		if err != nil {
			t.Fatalf("%s/tool_loop: %v", r.targetName, err)
		}
		messages = append(messages, resp.ToAssistantMessage(), resultMessage)
	}
	advertised := map[string]bool{}
	for _, tool := range doc.Tools {
		advertised[tool.Name] = true
	}
	if !maps.Equal(called, advertised) || failed == 0 {
		t.Fatalf("%s/tool_loop: called only %v, with %d failed results", r.targetName, called, failed)
	}
	if _, ended := answer.FinishReason.(FinishReasonEndTurn); !ended || !strings.Contains(answer.Text(), "4101") {
		t.Fatalf("%s/tool_loop: unexpected answer %q (%#v)", r.targetName, answer.Text(), answer.FinishReason)
	}
	logSmokeOK(t, r.targetName, r.model, "tool_loop", usages...)
}

// media_input: an image and a PDF as data, in one message with a question about both. A
// model that takes no images refuses it.
func (r smokeEdgeRun) mediaInput(t *testing.T, ctx context.Context) {
	doc := readSmokeMedia(t)
	resp, err := chatOf(t, r.direct).Dispatch(ctx, LlmRequest{
		Model: r.model,
		Messages: []Message{{Role: RoleUser, Content: []ContentBlock{
			ImageBlock{Source: Base64Source{MediaType: doc.Image.MediaType, Data: doc.Image.Data}},
			DocumentBlock{
				Source:   Base64Source{MediaType: doc.Document.MediaType, Data: doc.Document.Data},
				Filename: &doc.Document.Filename,
			},
			TextBlock{Text: doc.Question},
		}}},
		MaxTokens: 1024,
	})
	if smokeRefusedByModel(err) {
		logSmokeRefused(t, r.targetName, r.model, "media_input", err)
		return
	}
	if err != nil {
		t.Fatalf("%s/media_input: dispatch failed: %v", r.targetName, err)
	}
	text := strings.ToLower(resp.Text())
	for _, word := range doc.AnswerContains {
		if !strings.Contains(text, word) {
			t.Fatalf("%s/media_input: unexpected answer %q", r.targetName, text)
		}
	}
	logSmokeOK(t, r.targetName, r.model, "media_input", resp.Usage)
}

// tool_media: a tool gives an image and no text. A model that takes no images refuses it.
func (r smokeEdgeRun) toolMedia(t *testing.T, ctx context.Context) {
	doc := readSmokeMedia(t)
	messages := []Message{UserMessage(doc.ToolQuestion)}
	lookRequest := func() LlmRequest {
		return LlmRequest{Model: r.model, Messages: messages, Tools: []ToolDefinition{doc.Tool}, MaxTokens: 1024}
	}
	turn1, err := chatOf(t, r.direct).Dispatch(ctx, lookRequest())
	if err != nil {
		t.Fatalf("%s/tool_media: turn 1 dispatch failed: %v", r.targetName, err)
	}
	var results []ToolResultBlock
	for _, call := range turn1.ToolUses() {
		picture := ImageBlock{Source: Base64Source{MediaType: doc.Image.MediaType, Data: doc.Image.Data}}
		results = append(results, ToolResultBlock{ToolUseID: call.ID, Media: []MediaBlock{picture}})
	}
	reply, err := ToolResultsMessage(results...)
	if err != nil {
		t.Fatalf("%s/tool_media: turn 1 called no tool: %v", r.targetName, err)
	}
	messages = append(messages, turn1.ToAssistantMessage(), reply)
	turn2, err := chatOf(t, r.direct).Dispatch(ctx, lookRequest())
	if smokeRefusedByModel(err) {
		logSmokeRefused(t, r.targetName, r.model, "tool_media", err)
		return
	}
	if err != nil {
		t.Fatalf("%s/tool_media: turn 2 dispatch failed: %v", r.targetName, err)
	}
	text := strings.ToLower(turn2.Text())
	for _, word := range doc.ToolAnswerContains {
		if !strings.Contains(text, word) {
			t.Fatalf("%s/tool_media: unexpected answer %q", r.targetName, text)
		}
	}
	logSmokeOK(t, r.targetName, r.model, "tool_media", turn1.Usage, turn2.Usage)
}

// web_search: the provider searches by itself, with a tool of the caller in the same
// request; the streamed answer then goes back whole, so the vendor checks its own blocks.
func (r smokeEdgeRun) webSearch(t *testing.T, ctx context.Context) {
	req := LlmRequest{
		Model: r.model,
		Messages: []Message{UserMessage("Search the web for the newest stable version of the Rust" +
			" programming language. Answer in one sentence.")},
		MaxTokens:     4096,
		Tools:         []ToolDefinition{smokeWeatherTool()},
		ProviderTools: []ProviderTool{WebSearchTool{}},
	}
	first := req
	if r.targetName == "gemini" {
		first.ProviderTools = []ProviderTool{WebSearchTool{
			TimeRange: &TimeRange{Start: "2026-10-01T00:00:00Z", End: "2026-12-01T00:00:00Z"},
		}}
	}
	turn1, _, err := smokeStreamCollect(ctx, chatOf(t, r.direct), first)
	if smokeRefusedByModel(err) {
		logSmokeRefused(t, r.targetName, r.model, "web_search", err)
		return
	}
	if err != nil {
		t.Fatalf("%s/web_search: turn 1 stream failed: %v", r.targetName, err)
	}
	cited, err := smokeCheckCitations(turn1)
	if err != nil {
		t.Fatalf("%s/web_search: %v", r.targetName, err)
	}
	if cited && r.vendor.providerToolBlocks && !smokeHasProviderTool(turn1) {
		t.Fatalf("%s/web_search: sources without a provider_tool block", r.targetName)
	}
	if strings.TrimSpace(turn1.Text()) == "" {
		t.Fatalf("%s/web_search: turn 1 returned empty text", r.targetName)
	}
	req.Messages = append(req.Messages, turn1.ToAssistantMessage(), UserMessage("Say that again in Norwegian."))
	turn2, err := chatOf(t, r.direct).Dispatch(ctx, req)
	if err != nil {
		t.Fatalf("%s/web_search: turn 2 dispatch failed: %v", r.targetName, err)
	}
	if strings.TrimSpace(turn2.Text()) == "" {
		t.Fatalf("%s/web_search: turn 2 returned empty text", r.targetName)
	}
	if !cited {
		logSmokeParams(t, r.targetName, r.model, "web_search", []*TokenUsage{turn1.Usage, turn2.Usage}, []string{"not_cited"})
		return
	}
	logSmokeOK(t, r.targetName, r.model, "web_search", turn1.Usage, turn2.Usage)
}

// web_fetch: the provider reads a page by its address.
func (r smokeEdgeRun) webFetch(t *testing.T, ctx context.Context) {
	if !r.vendor.webFetch {
		return
	}
	resp, err := chatOf(t, r.direct).Dispatch(ctx, LlmRequest{
		Model:         r.model,
		Messages:      []Message{UserMessage("Fetch https://example.com and quote the heading of the page.")},
		MaxTokens:     4096,
		ProviderTools: []ProviderTool{WebFetchTool{}},
	})
	if smokeRefusedByModel(err) {
		logSmokeRefused(t, r.targetName, r.model, "web_fetch", err)
		return
	}
	if err != nil {
		t.Fatalf("%s/web_fetch: dispatch failed: %v", r.targetName, err)
	}
	if !strings.Contains(strings.ToLower(resp.Text()), "example domain") {
		t.Fatalf("%s/web_fetch: unexpected answer %q", r.targetName, resp.Text())
	}
	if r.vendor.providerToolBlocks && !smokeHasProviderTool(resp) {
		t.Fatalf("%s/web_fetch: no provider_tool block", r.targetName)
	}
	logSmokeOK(t, r.targetName, r.model, "web_fetch", resp.Usage)
}

// code_execution: the provider runs code the model writes; the streamed answer then goes back
// whole, with its container where the provider names one.
func (r smokeEdgeRun) codeExecution(t *testing.T, ctx context.Context) {
	if r.vendor.kind == ProviderKindOpenRouter {
		return
	}
	req := LlmRequest{
		Model:         r.model,
		Messages:      []Message{UserMessage("Use code execution to add up the first 20 prime numbers. Reply with only the number.")},
		MaxTokens:     4096,
		ProviderTools: []ProviderTool{CodeExecutionTool{}},
	}
	turn1, _, err := smokeStreamCollect(ctx, chatOf(t, r.direct), req)
	if smokeRefusedByModel(err) {
		logSmokeRefused(t, r.targetName, r.model, "code_execution", err)
		return
	}
	if err != nil {
		t.Fatalf("%s/code_execution: turn 1 stream failed: %v", r.targetName, err)
	}
	if !strings.Contains(turn1.Text(), "639") || !smokeHasProviderTool(turn1) {
		t.Fatalf("%s/code_execution: expected 639 and a provider_tool block, got %q", r.targetName, turn1.Text())
	}
	container := turn1.ContainerID()
	if container == nil && r.vendor.kind != ProviderKindGemini {
		t.Fatalf("%s/code_execution: no container id", r.targetName)
	}
	req.Messages = append(req.Messages, turn1.ToAssistantMessage(),
		UserMessage("Now use code execution to subtract 39 from it. Reply with only the number."))
	req.ProviderTools = []ProviderTool{CodeExecutionTool{Container: container}}
	turn2, err := chatOf(t, r.direct).Dispatch(ctx, req)
	if err != nil {
		t.Fatalf("%s/code_execution: turn 2 dispatch failed: %v", r.targetName, err)
	}
	if !strings.Contains(turn2.Text(), "600") {
		t.Fatalf("%s/code_execution: expected 600, got %q", r.targetName, turn2.Text())
	}
	logSmokeOK(t, r.targetName, r.model, "code_execution", turn1.Usage, turn2.Usage)
}

// computer_use: the model asks for a screenshot by its provider's own tool, streamed; the call
// then goes back whole with a picture as the answer. Gemini wants the page's address beside it.
func (r smokeEdgeRun) computerUse(t *testing.T, ctx context.Context) {
	if r.vendor.kind == ProviderKindOpenRouter {
		return
	}
	doc := readSmokeMedia(t)
	req := LlmRequest{
		Model:       r.model,
		Messages:    []Message{UserMessage(doc.ScreenQuestion)},
		MaxTokens:   2048,
		ComputerUse: &ComputerUse{Environment: ComputerEnvironmentBrowser},
	}
	turn1, _, err := smokeStreamCollect(ctx, chatOf(t, r.direct), req)
	if smokeRefusedByModel(err) {
		logSmokeRefused(t, r.targetName, r.model, "computer_use", err)
		return
	}
	if err != nil {
		t.Fatalf("%s/computer_use: turn 1 stream failed: %v", r.targetName, err)
	}
	gemini := r.vendor.kind == ProviderKindGemini
	var data map[string]any
	if gemini {
		data = map[string]any{"url": "https://example.com/"}
	}
	var results []ToolResultBlock
	for _, call := range turn1.ToolUses() {
		if (call.Toolset == nil) != gemini {
			t.Fatalf("%s/computer_use: turn 1 made no marked call: %#v", r.targetName, call)
		}
		picture := ImageBlock{Source: Base64Source{MediaType: doc.Image.MediaType, Data: doc.Image.Data}}
		results = append(results, ToolResultBlock{ToolUseID: call.ID, Media: []MediaBlock{picture}, Data: data})
	}
	resultMessage, err := ToolResultsMessage(results...)
	if err != nil {
		t.Fatalf("%s/computer_use: turn 1 made no call: %v", r.targetName, err)
	}
	req.Messages = append(req.Messages, turn1.ToAssistantMessage(), resultMessage)
	turn2, err := chatOf(t, r.direct).Dispatch(ctx, req)
	if err != nil {
		t.Fatalf("%s/computer_use: turn 2 dispatch failed: %v", r.targetName, err)
	}
	text := strings.ToLower(turn2.Text())
	for _, word := range doc.ToolAnswerContains {
		if !strings.Contains(text, word) {
			t.Fatalf("%s/computer_use: unexpected answer %q", r.targetName, text)
		}
	}
	logSmokeOK(t, r.targetName, r.model, "computer_use", turn1.Usage, turn2.Usage)
}

// mcp: the provider lists a public MCP server's tools and calls them itself; the answer then
// goes back whole for a second turn, which the vendor must take.
func (r smokeEdgeRun) mcp(t *testing.T, ctx context.Context) {
	if r.vendor.kind == ProviderKindOpenRouter {
		return
	}
	mcp := []ProviderTool{MCPTool{Servers: []MCPServer{{Name: smokeMCPServerName, URL: smokeMCPServerURL}}}}
	req := LlmRequest{
		Model:         r.model,
		Messages:      []Message{UserMessage("Use the docs server to find what the Responses API is. Answer in one sentence.")},
		MaxTokens:     4096,
		ProviderTools: mcp,
	}
	turn1, err := chatOf(t, r.direct).Dispatch(ctx, req)
	if smokeRefusedByModel(err) {
		logSmokeRefused(t, r.targetName, r.model, "mcp", err)
		return
	}
	if err != nil {
		t.Fatalf("%s/mcp: turn 1 dispatch failed: %v", r.targetName, err)
	}
	if !smokeHasProviderTool(turn1) {
		t.Fatalf("%s/mcp: turn 1 has no provider_tool block", r.targetName)
	}
	if strings.TrimSpace(turn1.Text()) == "" {
		t.Fatalf("%s/mcp: turn 1 has no text", r.targetName)
	}
	req.Messages = append(req.Messages, turn1.ToAssistantMessage(),
		UserMessage("Now name one built-in tool of that API, in a few words."))
	turn2, err := chatOf(t, r.direct).Dispatch(ctx, req)
	if err != nil {
		t.Fatalf("%s/mcp: turn 2 dispatch failed: %v", r.targetName, err)
	}
	if strings.TrimSpace(turn2.Text()) == "" {
		t.Fatalf("%s/mcp: turn 2 has no text", r.targetName)
	}
	logSmokeOK(t, r.targetName, r.model, "mcp", turn1.Usage, turn2.Usage)
}

// tool_search: three deferred tools behind the provider's tool search; the model must find and
// call the weather tool, and the answer goes back whole with the result. OpenAI takes the call
// back only with its namespace.
func (r smokeEdgeRun) toolSearch(t *testing.T, ctx context.Context) {
	if r.vendor.kind != ProviderKindAnthropic && r.vendor.kind != ProviderKindOpenAI {
		return
	}
	deferred := true
	other := func(name, description string) ToolDefinition {
		return ToolDefinition{
			Name:        name,
			Description: description,
			InputSchema: map[string]any{
				"type":                 "object",
				"properties":           map[string]any{"city": map[string]any{"type": "string"}},
				"required":             []string{"city"},
				"additionalProperties": false,
			},
			DeferLoading: &deferred,
		}
	}
	weather := smokeWeatherTool()
	weather.DeferLoading = &deferred
	req := LlmRequest{
		Model:     r.model,
		Messages:  []Message{UserMessage("What is the weather in Oslo? Use your tools.")},
		MaxTokens: 1024,
		Tools: []ToolDefinition{
			weather,
			other("get_stock_price", "Return the price of a stock."),
			other("send_email", "Send an email."),
		},
		ProviderTools: []ProviderTool{ToolSearchTool{}},
	}
	turn1, err := chatOf(t, r.direct).Dispatch(ctx, req)
	if smokeRefusedByModel(err) {
		logSmokeRefused(t, r.targetName, r.model, "tool_search", err)
		return
	}
	if err != nil {
		t.Fatalf("%s/tool_search: turn 1 dispatch failed: %v", r.targetName, err)
	}
	if !smokeHasProviderTool(turn1) {
		t.Fatalf("%s/tool_search: turn 1 has no provider_tool block", r.targetName)
	}
	calls := turn1.ToolUses()
	callIndex := slices.IndexFunc(calls, func(call ToolUseBlock) bool { return call.Name == "get_weather" })
	if callIndex < 0 {
		t.Fatalf("%s/tool_search: turn 1 did not call get_weather", r.targetName)
	}
	result, err := ToolResultsMessage(ToolResultBlock{ToolUseID: calls[callIndex].ID, Output: "Sunny, 3 C"})
	if err != nil {
		t.Fatalf("%s/tool_search: %v", r.targetName, err)
	}
	req.Messages = append(req.Messages, turn1.ToAssistantMessage(), result)
	turn2, err := chatOf(t, r.direct).Dispatch(ctx, req)
	if err != nil {
		t.Fatalf("%s/tool_search: turn 2 dispatch failed: %v", r.targetName, err)
	}
	if strings.TrimSpace(turn2.Text()) == "" {
		t.Fatalf("%s/tool_search: turn 2 has no text", r.targetName)
	}
	logSmokeOK(t, r.targetName, r.model, "tool_search", turn1.Usage, turn2.Usage)
}

// thinking_replay: streamed reasoning with its signature (Anthropic), encrypted content
// (OpenAI, OpenRouter) or tool call signature (Gemini), then the reply replayed verbatim with
// the tool result; the vendor checks it. A model without reasoning refuses the level.
func (r smokeEdgeRun) thinkingReplay(t *testing.T, ctx context.Context) {
	high := ReasoningHigh
	turn1 := smokeWeatherRequest(r.model, "First count the prime numbers below 200, then call get_weather for Oslo.", 4096)
	turn1.ToolChoice = ToolChoiceAuto{}
	turn1.Reasoning = &high
	turn1Resp, seen, err := smokeStreamCollect(ctx, chatOf(t, r.direct), turn1)
	if r.vendor.reasoningOptional && smokeRefusedByModel(err) {
		logSmokeRefused(t, r.targetName, r.model, "thinking_replay", err)
		return
	}
	if err != nil {
		t.Fatalf("%s/thinking_replay: turn 1 stream failed: %v", r.targetName, err)
	}
	var proof bool
	var chunk string
	switch r.vendor.thinkingProof {
	case smokeProofSignature:
		proof, chunk = smokeHasSignedThinking(turn1Resp.Content), "thinking_signature"
	case smokeProofEncrypted:
		proof, chunk = smokeHasEncryptedThinking(turn1Resp.Content), "thinking_encrypted"
	case smokeProofToolSignature:
		proof, chunk = smokeHasSignedToolUse(turn1Resp.Content), "tool_use_signature"
	default:
		panic(fmt.Sprintf("unknown thinking proof %d", r.vendor.thinkingProof))
	}
	calls := turn1Resp.ToolUses()
	notReasoned := r.vendor.reasoningOptional && !slices.ContainsFunc(turn1Resp.Content, func(b ContentBlock) bool {
		_, ok := b.(ThinkingBlock)
		return ok
	})
	if (!notReasoned && (!proof || !slices.Contains(seen, chunk))) || len(calls) == 0 {
		t.Fatalf("%s/thinking_replay: expected replayable thinking (%s) and a tool call, saw %v and %d calls",
			r.targetName, chunk, seen, len(calls))
	}
	results := make([]ToolResultBlock, 0, len(calls))
	for _, call := range calls {
		results = append(results, ToolResultBlock{ToolUseID: call.ID, Output: smokeToolOutput})
	}
	resultsMsg, err := ToolResultsMessage(results...)
	if err != nil {
		t.Fatalf("%s/thinking_replay: %v", r.targetName, err)
	}
	messages := append(append([]Message{}, turn1.Messages...), turn1Resp.ToAssistantMessage(), resultsMsg)
	turn2 := LlmRequest{
		Model:      r.model,
		Messages:   messages,
		MaxTokens:  4096,
		Tools:      []ToolDefinition{smokeWeatherTool()},
		ToolChoice: ToolChoiceAuto{},
		Reasoning:  &high,
	}
	turn2Resp, err := chatOf(t, r.direct).Dispatch(ctx, turn2)
	if err != nil {
		t.Fatalf("%s/thinking_replay: turn 2 failed: %v", r.targetName, err)
	}
	if strings.TrimSpace(concatTextBlocks(turn2Resp.Content)) == "" {
		t.Fatalf("%s/thinking_replay: turn 2 returned no text", r.targetName)
	}
	if notReasoned {
		logSmokeParams(t, r.targetName, r.model, "thinking_replay", []*TokenUsage{turn1Resp.Usage, turn2Resp.Usage}, []string{"not_reasoned"})
		return
	}
	logSmokeOK(t, r.targetName, r.model, "thinking_replay", turn1Resp.Usage, turn2Resp.Usage)
}

// cancel_stream: cancelling after the first text delta ends the stream as cancelled.
func (r smokeEdgeRun) cancelStream(t *testing.T, ctx context.Context) {
	req := LlmRequest{
		Model:     r.model,
		Messages:  []Message{SystemMessage(smokeSystemPrompt), UserMessage("Write the numbers from 1 to 300, one per line.")},
		MaxTokens: 1024,
	}
	callCtx, callCancel := context.WithCancel(ctx)
	defer callCancel()
	stream, err := chatOf(t, r.direct).DispatchStream(callCtx, req)
	if err != nil {
		t.Fatalf("%s/cancel_stream: dispatch_stream failed: %v", r.targetName, err)
	}
	defer stream.Close()
	// The watchdog cancels too, so a stream that never sends text still ends; the flag
	// tells its cancel from the check's.
	var timedOut atomic.Bool
	watchdog := time.AfterFunc(30*time.Second, func() {
		timedOut.Store(true)
		callCancel()
	})
	defer watchdog.Stop()
	cancelled := false
	for chunk, err := range stream.All() {
		if err != nil {
			pe := smokeProviderError(err)
			if pe == nil || pe.Kind != ErrKindCancelled {
				t.Fatalf("%s/cancel_stream: unexpected error %v", r.targetName, err)
			}
			cancelled = true
			break
		}
		if _, ok := chunk.(TextDeltaChunk); ok && callCtx.Err() == nil {
			callCancel()
		}
	}
	watchdog.Stop()
	if timedOut.Load() {
		t.Fatalf("%s/cancel_stream: no cancelled within 30 s", r.targetName)
	}
	if !cancelled {
		t.Fatalf("%s/cancel_stream: stream ended without cancelled", r.targetName)
	}
	logSmokeOK(t, r.targetName, r.model, "cancel_stream")
}

// embeddings: texts that mean the same lie closer, and a text that is too long is refused.
func (r smokeEdgeRun) embeddings(t *testing.T, ctx context.Context) {
	if r.vendor.embeddingModel == "" {
		return
	}
	embedder, ok := r.recorded.Embedder()
	if !ok {
		t.Fatalf("%s/embeddings: the provider gives out no embedder", r.targetName)
	}
	dimensions := uint32(128)
	resp, err := embedder.Embed(ctx, EmbeddingRequest{Model: r.vendor.embeddingModel, Inputs: smokeEmbeddingTexts, Dimensions: &dimensions})
	if err != nil {
		t.Fatalf("%s/embeddings: embed failed: %v", r.targetName, err)
	}
	if len(resp.Embeddings) != 3 {
		t.Fatalf("%s/embeddings: %d vectors for 3 texts", r.targetName, len(resp.Embeddings))
	}
	for _, vector := range resp.Embeddings {
		if len(vector) != 128 {
			t.Fatalf("%s/embeddings: a vector of %d numbers, not 128", r.targetName, len(vector))
		}
	}
	near := smokeCosine(resp.Embeddings[0], resp.Embeddings[1])
	far := smokeCosine(resp.Embeddings[0], resp.Embeddings[2])
	if math.IsNaN(near) || math.IsNaN(far) || near <= far {
		t.Fatalf("%s/embeddings: texts that mean the same are not closer: %v and %v", r.targetName, near, far)
	}
	if resp.Usage == nil || resp.Usage.InputTokens == 0 {
		t.Fatalf("%s/embeddings: no token count", r.targetName)
	}
	_, err = embedder.Embed(ctx, EmbeddingRequest{Model: r.vendor.embeddingModel, Inputs: []string{strings.Repeat("word ", 10_000)}})
	if pe := smokeProviderError(err); pe == nil || pe.Kind != ErrKindContextExceeded {
		t.Fatalf("%s/embeddings: expected context_exceeded for a long text, got %v", r.targetName, err)
	}
	logSmokeOK(t, r.targetName, r.model, "embeddings", embedCallUsage(resp))
}

// transcription: the recording comes back as text, with word times and a speaker where the
// provider has them.
func (r smokeEdgeRun) transcription(t *testing.T, ctx context.Context) {
	if r.vendor.transcriptionModel == "" {
		return
	}
	transcriber, ok := r.recorded.Transcriber()
	if !ok {
		t.Fatalf("%s/transcription: the provider gives out no transcriber", r.targetName)
	}
	recording := readSmokeMedia(t).Recording
	detailed := r.recorded.Kind() != ProviderKindOpenAI
	resp, err := transcriber.Transcribe(ctx, TranscriptionRequest{
		Model:          r.vendor.transcriptionModel,
		Audio:          Base64Source{MediaType: recording.MediaType, Data: recording.Data},
		Languages:      []string{recording.Language},
		Vocabulary:     []string{recording.Term},
		WordTimestamps: detailed,
		Speakers:       detailed,
	})
	if err != nil {
		t.Fatalf("%s/transcription: transcribe failed: %v", r.targetName, err)
	}
	if !strings.Contains(strings.ToLower(resp.Text), recording.Says) {
		t.Fatalf("%s/transcription: unexpected transcript %q", r.targetName, resp.Text)
	}
	if detailed && resp.Words[0].Start >= resp.Words[len(resp.Words)-1].End {
		t.Fatalf("%s/transcription: the words are not in order: %v", r.targetName, resp.Words)
	}
	if resp.Usage == nil {
		t.Fatalf("%s/transcription: no usage", r.targetName)
	}
	logSmokeOK(t, r.targetName, r.model, "transcription", transcribeCallUsage(resp))
}

// image: one image from a text, and that image changed.
func (r smokeEdgeRun) image(t *testing.T, ctx context.Context) {
	if r.vendor.imageModel == "" {
		return
	}
	generator, ok := r.recorded.ImageGenerator()
	if !ok {
		t.Fatalf("%s/image: the provider gives out no image generator", r.targetName)
	}
	media := readSmokeMedia(t)
	req := ImageRequest{Model: r.vendor.imageModel, OutputFormat: new(ImageFormatJPEG)}
	if r.recorded.Kind() != ProviderKindGemini {
		req.Quality = new("low")
	}
	var usages []*TokenUsage
	for _, prompt := range []string{media.ImagePrompt, media.ImageEditPrompt} {
		req.Prompt = prompt
		resp, err := generator.GenerateImage(ctx, req)
		if err != nil {
			t.Fatalf("%s/image: %q failed: %v", r.targetName, prompt, err)
		}
		image := resp.Images[0]
		if image.MediaType != "image/jpeg" || !bytes.HasPrefix(image.Data, []byte("\xff\xd8\xff")) {
			t.Fatalf("%s/image: %q: not a JPEG: %v", r.targetName, prompt, image)
		}
		req.Images = []MediaSource{Base64Source{
			MediaType: image.MediaType, Data: base64.StdEncoding.EncodeToString(image.Data),
		}}
		usage := imageCallUsage(resp)
		if usage == nil {
			t.Fatalf("%s/image: no usage", r.targetName)
		}
		usages = append(usages, usage)
	}
	logSmokeOK(t, r.targetName, r.model, "image", usages...)
}

// speech: a sentence read aloud as WAV; speech_stream: the same as PCM while it is made.
func (r smokeEdgeRun) speech(t *testing.T, ctx context.Context) {
	if r.vendor.speechModel == "" {
		return
	}
	logSmokeOK(t, r.targetName, r.model, "speech", smokeSpeak(t, ctx, r.recorded, r.targetName, r.vendor.speechModel, r.vendor.speechVoice))
}

func (r smokeEdgeRun) speechStream(t *testing.T, ctx context.Context) {
	if r.vendor.speechModel == "" {
		return
	}
	logSmokeOK(t, r.targetName, r.model, "speech_stream",
		smokeSpeakStream(t, ctx, r.recorded, r.targetName, r.vendor.speechModel, r.vendor.speechVoice))
}

// smokeDecisionText is the message the decisions check asks about.
const smokeDecisionText = "My parcel arrived today and the screen is cracked. I want to send it back and get my money back."

// smokeDecisionTeams are the options of the check's choice question.
var smokeDecisionTeams = []string{"billing", "shipping", "returns"}

// smokeDecisionRequest asks the three questions of the decisions check about a state, one of each kind. The yes/no
// question carries no definitions: OpenAI refuses them.
func smokeDecisionRequest(model string, state DecisionState) DecisionRequest {
	options := make([]ChoiceOption, len(smokeDecisionTeams))
	for i, name := range smokeDecisionTeams {
		options[i] = ChoiceOption{Name: name}
	}
	return DecisionRequest{
		Model: model,
		State: state,
		Questions: []Question{
			YesNoQuestion{ID: "complaint", Instructions: "The customer is complaining."},
			ChoiceQuestion{ID: "team", Instructions: "Which team should handle this message?", Options: options},
			ScoreQuestion{ID: "urgency", Instructions: "How urgent is this message?", Levels: []string{"low", "medium", "high"}},
		},
	}
}

// smokeDecide is one call of the decisions check: the three questions about state, and what their answers must hold.
// The confidence, and the probabilities of a choice, may be absent. It returns the usage, nil when the provider counts
// no tokens.
func smokeDecide(t *testing.T, ctx context.Context, provider Provider, targetName, decisionModel string, state DecisionState) *TokenUsage {
	t.Helper()
	decider, ok := provider.Decider()
	if !ok {
		t.Fatalf("%s/decisions: the provider gives out no decider", targetName)
	}
	resp, err := decider.Decide(ctx, smokeDecisionRequest(decisionModel, state))
	if err != nil {
		t.Fatalf("%s/decisions: decide failed: %v", targetName, err)
	}
	if len(resp.Answers) != 3 {
		t.Fatalf("%s/decisions: %d answers to 3 questions", targetName, len(resp.Answers))
	}
	complaint, isYesNo := resp.Answers[0].(YesNoAnswer)
	team, isChoice := resp.Answers[1].(ChoiceAnswer)
	urgency, isScore := resp.Answers[2].(ScoreAnswer)
	if !isYesNo || !isChoice || !isScore {
		t.Fatalf("%s/decisions: not a yes/no, a choice and a score, each answered: %#v", targetName, resp.Answers)
	}
	if complaint.ID != "complaint" || team.ID != "team" || urgency.ID != "urgency" {
		t.Fatalf("%s/decisions: the answers are not in question order: %s, %s, %s", targetName, complaint.ID, team.ID, urgency.ID)
	}
	if complaint.Probability == nil {
		t.Fatalf("%s/decisions: the yes/no answer has no probability", targetName)
	}
	if *complaint.Probability <= 0.5 {
		t.Fatalf("%s/decisions: the complaint is not seen: yes %v", targetName, *complaint.Probability)
	}
	smokeCheckChoice(t, targetName, team)
	if urgency.Score == nil {
		t.Fatalf("%s/decisions: the score answer has no score", targetName)
	}
	if *urgency.Score < 0 || *urgency.Score > 2 {
		t.Fatalf("%s/decisions: the score is not from 0 to 2: %v", targetName, *urgency.Score)
	}
	return decideCallUsage(resp)
}

// smokeCheckChoice requires the pick to be one of the teams and, when probabilities came, the most probable one, with
// the probabilities in option order.
func smokeCheckChoice(t *testing.T, targetName string, team ChoiceAnswer) {
	t.Helper()
	if team.Choice == nil {
		t.Fatalf("%s/decisions: the choice answer has no pick", targetName)
	}
	pick := slices.Index(smokeDecisionTeams, *team.Choice)
	if pick < 0 {
		t.Fatalf("%s/decisions: the pick is no option: %s", targetName, *team.Choice)
	}
	if team.Probabilities == nil {
		return
	}
	if !slices.EqualFunc(team.Probabilities, smokeDecisionTeams, func(p ChoiceProbability, name string) bool { return p.Name == name }) {
		t.Fatalf("%s/decisions: the probabilities are not in option order: %v", targetName, team.Probabilities)
	}
	for _, p := range team.Probabilities {
		if p.Probability > team.Probabilities[pick].Probability {
			t.Fatalf("%s/decisions: the pick %s is not the most probable: %v", targetName, *team.Choice, team.Probabilities)
		}
	}
}

// decisions: a yes/no, a choice and a score about one text, a model the vendor does not have refused, and on OpenAI the
// same questions about a JSON object.
func (r smokeEdgeRun) decisions(t *testing.T, ctx context.Context) {
	if r.vendor.decisionModel == "" {
		return
	}
	counted := func(state DecisionState) *TokenUsage {
		t.Helper()
		usage := smokeDecide(t, ctx, r.recorded, r.targetName, r.vendor.decisionModel, state)
		if usage == nil || *usage.InputTokens == 0 {
			t.Fatalf("%s/decisions: %s state: no token count", r.targetName, state.DecisionStateKind())
		}
		return usage
	}
	text := TextState{Text: smokeDecisionText}
	usages := []*TokenUsage{counted(text)}

	decider, _ := r.recorded.Decider()
	resp, err := decider.Decide(ctx, smokeDecisionRequest(r.vendor.unknownModel, text))
	if pe := smokeProviderError(err); pe == nil || pe.Kind != ErrKindStatus {
		t.Fatalf("%s/decisions: expected a status error for an unknown model, got %#v, %v", r.targetName, resp, err)
	}

	if r.vendor.kind == ProviderKindOpenAI {
		usages = append(usages, counted(JSONState{
			Value: map[string]any{"order": 4471, "channel": "email", "message": smokeDecisionText},
		}))
	}
	logSmokeOK(t, r.targetName, r.model, "decisions", usages...)
}

// runSmokeSystemOne runs the decisions check of a System One server of one's own, its only check: it has no chat, and
// may count no tokens.
func runSmokeSystemOne(t *testing.T, ctx context.Context, provider Provider, targetName, model string) {
	t.Helper()
	t.Run("decisions", func(t *testing.T) {
		usage := smokeDecide(t, ctx, provider, targetName, model, TextState{Text: smokeDecisionText})
		logSmokeOK(t, targetName, model, "decisions", usage)
	})
}

// error_unknown_model and error_bad_key: vendor refusals surface as status errors.
func (r smokeEdgeRun) errorUnknownModel(t *testing.T, ctx context.Context) {
	req := LlmRequest{
		Model:     r.vendor.unknownModel,
		Messages:  []Message{UserMessage(smokePongPrompt)},
		MaxTokens: 16,
	}
	resp, err := chatOf(t, r.direct).Dispatch(ctx, req)
	if !isSmokeStatus(err, r.vendor.unknownModelStatus) {
		t.Fatalf("%s/error_unknown_model: expected status %d, got %#v, %v", r.targetName, r.vendor.unknownModelStatus, resp, err)
	}
	logSmokeOK(t, r.targetName, r.model, "error_unknown_model")
}

func (r smokeEdgeRun) errorBadKey(t *testing.T, ctx context.Context) {
	req := LlmRequest{
		Model:     r.model,
		Messages:  []Message{UserMessage(smokePongPrompt)},
		MaxTokens: 16,
	}
	resp, err := chatOf(t, r.badKey).Dispatch(ctx, req)
	if !isSmokeStatus(err, r.vendor.badKeyStatus) {
		t.Fatalf("%s/error_bad_key: expected status %d, got %#v, %v", r.targetName, r.vendor.badKeyStatus, resp, err)
	}
	logSmokeOK(t, r.targetName, r.model, "error_bad_key")
}

const (
	// smokeMCPServerURL is a public MCP server that takes no token, which every provider with MCP
	// servers can reach.
	smokeMCPServerURL = "https://developers.openai.com/mcp"
	// smokeMCPServerName is the server's name: Gemini takes no - in it.
	smokeMCPServerName = "openai_docs"
)

func smokeHasProviderTool(resp *LlmResponse) bool {
	return slices.ContainsFunc(resp.Content, func(block ContentBlock) bool {
		_, ok := block.(ProviderToolBlock)
		return ok
	})
}

// smokeCheckCitations reports whether the answer names a source; one without a web address or
// outside its text is an error.
func smokeCheckCitations(resp *LlmResponse) (cited bool, err error) {
	for _, block := range resp.Content {
		text, ok := block.(TextBlock)
		if !ok {
			continue
		}
		length := uint64(utf8.RuneCountInString(text.Text))
		for _, c := range text.Citations {
			cited = true
			if c.URL == nil || !strings.HasPrefix(*c.URL, "http") || (c.End != nil && *c.End > length) {
				raw, _ := json.Marshal(c)
				return cited, fmt.Errorf("citation %s does not fit a text of %d", raw, length)
			}
		}
	}
	return cited, nil
}

func smokeHasThinking(blocks []ContentBlock) bool {
	for _, block := range blocks {
		switch block.(type) {
		case ThinkingBlock:
			return true
		case TextBlock, ImageBlock, DocumentBlock, ToolUseBlock, ToolResultBlock, RedactedThinkingBlock, ProviderToolBlock:
		}
	}
	return false
}

func smokeHasSignedThinking(blocks []ContentBlock) bool {
	for _, block := range blocks {
		switch b := block.(type) {
		case ThinkingBlock:
			if b.Signature != nil && *b.Signature != "" {
				return true
			}
		case TextBlock, ImageBlock, DocumentBlock, ToolUseBlock, ToolResultBlock, RedactedThinkingBlock, ProviderToolBlock:
		}
	}
	return false
}

func smokeHasEncryptedThinking(blocks []ContentBlock) bool {
	for _, block := range blocks {
		switch b := block.(type) {
		case ThinkingBlock:
			if b.Encrypted != nil && *b.Encrypted != "" {
				return true
			}
		case TextBlock, ImageBlock, DocumentBlock, ToolUseBlock, ToolResultBlock, RedactedThinkingBlock, ProviderToolBlock:
		}
	}
	return false
}

func smokeHasSignedToolUse(blocks []ContentBlock) bool {
	for _, block := range blocks {
		switch b := block.(type) {
		case ToolUseBlock:
			if b.Signature != nil && *b.Signature != "" {
				return true
			}
		case TextBlock, ImageBlock, DocumentBlock, ThinkingBlock, ToolResultBlock, RedactedThinkingBlock, ProviderToolBlock:
		}
	}
	return false
}

// writeSmokeCassette writes the cassette to SMOKE_CASSETTE_DIR/go-<target>.json when that is set.
func writeSmokeCassette(t *testing.T, recorder *RecordingProvider, targetName string) {
	t.Helper()
	dir := envTrimmed("SMOKE_CASSETTE_DIR")
	if dir == "" {
		return
	}
	data, err := json.MarshalIndent(recorder.IntoCassette("smoke/"+targetName), "", "  ")
	if err != nil {
		t.Fatalf("%s: cassette: %v", targetName, err)
	}
	path := filepath.Join(dir, "go-"+targetName+".json")
	if err := os.WriteFile(path, append(data, '\n'), 0o644); err != nil {
		t.Fatalf("%s: cassette: %v", targetName, err)
	}
	t.Logf("[smoke] target=%s cassette=%s", targetName, path)
}

func startSmokeTCKServer(t *testing.T, root string) string {
	t.Helper()
	manifest := filepath.Join(root, "tck", "server", "Cargo.toml")
	bin := filepath.Join(root, "tck", "server", "target", "debug", "llm-client-tck-server")
	wireDir := filepath.Join(root, "tck", "smoke-selftest")

	build := exec.Command("cargo", "build", "--quiet", "--locked", "--manifest-path", manifest)
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("cargo build tck/server failed: %v\n%s", err, string(out))
	}

	var cmd *exec.Cmd
	if _, err := os.Stat(bin); err == nil {
		cmd = exec.Command(bin, "--wire-dir", wireDir, "--port", "0")
	} else {
		cmd = exec.Command("cargo", "run", "--quiet", "--locked", "--manifest-path", manifest, "--", "--wire-dir", wireDir, "--port", "0")
	}
	cmd.Stderr = os.Stderr
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatalf("tck-server stdout pipe: %v", err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatalf("start tck-server: %v", err)
	}
	t.Cleanup(func() {
		if cmd.Process != nil {
			_ = cmd.Process.Kill()
		}
		_ = cmd.Wait()
	})

	reader := bufio.NewReader(stdout)
	line, err := reader.ReadString('\n')
	if err != nil {
		t.Fatalf("read TCK_SERVER_URL: %v", err)
	}
	trimmed := strings.TrimSpace(line)
	if !strings.HasPrefix(trimmed, "TCK_SERVER_URL=") {
		t.Fatalf("unexpected tck-server startup line: %q", line)
	}
	return strings.TrimPrefix(trimmed, "TCK_SERVER_URL=")
}

func TestSmokeHarnessLoopbackSelfTest(t *testing.T) {
	if _, ci := os.LookupEnv("CI"); ci {
		t.Skip("the smoke harness runs only on a developer machine, not in CI")
	}
	root := repoRoot(t)
	serverURL := startSmokeTCKServer(t, root)
	httpClient := &http.Client{Timeout: 30 * time.Second}

	// Each case is a target named by its scenario id; its base URL is the session's.
	cases := []liveSmokeTarget{
		{
			name:      "smoke/openai",
			profileID: "smoke-openai",
			kind:      ProviderKindOpenAI,
			model:     "gpt-6-luna",
			apiKey:    "sk-smoke-openai",
		},
		{
			name:      "smoke/gemini",
			profileID: "smoke-gemini",
			kind:      ProviderKindGemini,
			model:     "gemini-3.5-flash-lite",
			apiKey:    "AIza-smoke-gemini",
		},
		{
			name:      "smoke/anthropic",
			profileID: "smoke-anthropic",
			kind:      ProviderKindAnthropic,
			model:     "claude-sonnet-4-6",
			apiKey:    "sk-ant-smoke",
		},
		{
			name:      "smoke/openrouter",
			profileID: "smoke-openrouter",
			kind:      ProviderKindOpenRouter,
			model:     "openai/gpt-6-luna",
			apiKey:    "sk-or-smoke",
		},
		{
			name:       "smoke/azure",
			profileID:  "smoke-azure",
			kind:       ProviderKindOpenAICompatible,
			model:      "gpt-6-luna",
			apiKey:     "az-smoke-key",
			apiVersion: "2025-04-01-preview",
			deployment: "gpt-6-luna",
		},
		{
			name:      "smoke/compat",
			profileID: "smoke-compat",
			kind:      ProviderKindOpenAICompatible,
			model:     "llama3.3",
		},
		{
			name:      "smoke/system_one",
			profileID: "smoke-system-one",
			kind:      ProviderKindSystemOne,
			model:     "laya",
		},
	}

	for _, sc := range cases {
		t.Run(sc.name, func(t *testing.T) {
			sid, baseURL := beginSmokeSelftestSession(t, httpClient, serverURL, sc.name)
			sc.baseURL = baseURL
			provider := newSmokeTargetProvider(t, sc)
			defer provider.Close()

			ctx, cancel := context.WithTimeout(t.Context(), 60*time.Second)
			defer cancel()
			edges := smokeEdgeVendorFor(sc.kind)
			if sc.kind == ProviderKindSystemOne {
				runSmokeSystemOne(t, ctx, provider, sc.name, sc.model)
			} else {
				runSmokeTarget(t, ctx, provider, sc.name, sc.model, edges)
			}
			if edges != nil && !t.Failed() {
				badKey := newSmokeBadKeyProvider(t, edges, baseURL)
				defer badKey.Close()
				runSmokeEdges(t, ctx, smokeEdgeRun{
					vendor: edges, recorded: provider, direct: provider, badKey: badKey, targetName: sc.name, model: sc.model,
				})
			}

			verifySmokeSelftestSession(t, httpClient, serverURL, sid, sc.name)
		})
	}
}

// beginSmokeSelftestSession begins the tck/server session of a scenario and returns its id and base URL.
func beginSmokeSelftestSession(t *testing.T, httpClient *http.Client, serverURL, scenarioID string) (sid, baseURL string) {
	t.Helper()
	beginBody, err := json.Marshal(map[string]string{"scenario_id": scenarioID})
	if err != nil {
		t.Fatalf("marshal begin body: %v", err)
	}
	resp, err := httpClient.Post(serverURL+"/__tck/session", "application/json", bytes.NewReader(beginBody))
	if err != nil {
		t.Fatalf("begin session %s: %v", scenarioID, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("begin session %s: unexpected status %d", scenarioID, resp.StatusCode)
	}
	var begin map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&begin); err != nil {
		t.Fatalf("decode begin session %s: %v", scenarioID, err)
	}
	sid, _ = jsonString(begin, "session_id")
	baseURL, _ = jsonString(begin, "base_url")
	if sid == "" || baseURL == "" {
		t.Fatalf("begin session %s: missing session_id or base_url: %v", scenarioID, begin)
	}
	return sid, baseURL
}

// verifySmokeSelftestSession asks tck/server whether the session's wire matched its scenario.
func verifySmokeSelftestSession(t *testing.T, httpClient *http.Client, serverURL, sid, scenarioID string) {
	t.Helper()
	verifyResp, err := httpClient.Post(serverURL+"/__tck/session/"+sid+"/verify", "application/json", nil)
	if err != nil {
		t.Fatalf("verify session %s: %v", scenarioID, err)
	}
	defer verifyResp.Body.Close()
	var verify map[string]any
	if err := json.NewDecoder(verifyResp.Body).Decode(&verify); err != nil {
		t.Fatalf("decode verify session %s: %v", scenarioID, err)
	}
	errs, _ := verify["errors"].([]any)
	if okVal, _ := verify["ok"].(bool); !okVal || len(errs) != 0 {
		t.Fatalf("tck/server wire verification failed for %s: %v", scenarioID, verify)
	}
}

// smokeNonEmpty returns a pointer to s, or nil when s is empty.
func smokeNonEmpty(s string) *string {
	if s == "" {
		return nil
	}
	return &s
}

// newSmokeTargetProvider builds the target's provider; it owns its own copy of the key, so the credential is closed
// before it returns. The caller closes the provider.
func newSmokeTargetProvider(t *testing.T, target liveSmokeTarget) Provider {
	t.Helper()
	var cred *ProviderCredential
	if target.apiKey != "" {
		c, err := NewAPIKeyCredential(target.apiKey)
		if err != nil {
			t.Fatalf("NewAPIKeyCredential(%s): %v", target.name, err)
		}
		cred = c
		defer cred.Close()
	}
	profile, err := NewProviderProfile(ProviderProfileParams{
		ID:         target.profileID,
		Kind:       target.kind,
		BaseURL:    smokeNonEmpty(target.baseURL),
		APIVersion: smokeNonEmpty(target.apiVersion),
		Deployment: smokeNonEmpty(target.deployment),
	})
	if err != nil {
		t.Fatalf("NewProviderProfile(%s): %v", target.name, err)
	}
	provider, err := CreateProvider(profile, cred, smokeClientOptions(t, target.name))
	if err != nil {
		t.Fatalf("CreateProvider(%s): %v", target.name, err)
	}
	return provider
}

type liveSmokeTarget struct {
	name       string
	profileID  string
	kind       ProviderKind
	model      string
	apiKey     string
	baseURL    string
	apiVersion string
	deployment string
}

// runSmokeCompatExtras checks what a server of one's own does beside chat, when its model is named. Such a server
// may count no tokens, and give no word times.
func runSmokeCompatExtras(t *testing.T, ctx context.Context, recorded Provider, targetName, model string) {
	t.Helper()
	if embeddingModel := envTrimmed("SMOKE_COMPAT_EMBEDDING_MODEL"); embeddingModel != "" {
		smokeCompatEmbeddings(t, ctx, recorded, targetName, embeddingModel)
		logSmokeOK(t, targetName, model, "embeddings")
	}
	if transcriptionModel := envTrimmed("SMOKE_COMPAT_TRANSCRIPTION_MODEL"); transcriptionModel != "" {
		smokeCompatTranscription(t, ctx, recorded, targetName, transcriptionModel)
		logSmokeOK(t, targetName, model, "transcription")
	}
	if speechModel := envTrimmed("SMOKE_COMPAT_SPEECH_MODEL"); speechModel != "" {
		logSmokeOK(t, targetName, model, "speech", smokeSpeak(t, ctx, recorded, targetName, speechModel, ""))
		logSmokeOK(t, targetName, model, "speech_stream", smokeSpeakStream(t, ctx, recorded, targetName, speechModel, ""))
	}
}

// smokeCompatEmbeddings checks that texts that mean the same come back closer than others.
func smokeCompatEmbeddings(t *testing.T, ctx context.Context, provider Provider, targetName, model string) {
	t.Helper()
	embedder, ok := provider.Embedder()
	if !ok {
		t.Fatalf("%s/embeddings: the provider gives out no embedder", targetName)
	}
	resp, err := embedder.Embed(ctx, EmbeddingRequest{Model: model, Inputs: smokeEmbeddingTexts})
	if err != nil {
		t.Fatalf("%s/embeddings: embed failed: %v", targetName, err)
	}
	if len(resp.Embeddings) != 3 {
		t.Fatalf("%s/embeddings: %d vectors for 3 texts", targetName, len(resp.Embeddings))
	}
	near := smokeCosine(resp.Embeddings[0], resp.Embeddings[1])
	far := smokeCosine(resp.Embeddings[0], resp.Embeddings[2])
	if math.IsNaN(near) || math.IsNaN(far) || near <= far {
		t.Fatalf("%s/embeddings: texts that mean the same are not closer: %v and %v", targetName, near, far)
	}
}

// smokeCompatTranscription checks that smoke-media.json's recording comes back as its words.
func smokeCompatTranscription(t *testing.T, ctx context.Context, provider Provider, targetName, model string) {
	t.Helper()
	transcriber, ok := provider.Transcriber()
	if !ok {
		t.Fatalf("%s/transcription: the provider gives out no transcriber", targetName)
	}
	recording := readSmokeMedia(t).Recording
	resp, err := transcriber.Transcribe(ctx, TranscriptionRequest{
		Model:     model,
		Audio:     Base64Source{MediaType: recording.MediaType, Data: recording.Data},
		Languages: []string{recording.Language},
	})
	if err != nil {
		t.Fatalf("%s/transcription: transcribe failed: %v", targetName, err)
	}
	if !strings.Contains(strings.ToLower(resp.Text), recording.Says) {
		t.Fatalf("%s/transcription: unexpected transcript %q", targetName, resp.Text)
	}
}

// smokeSpeechRequest asks for smoke-media.json's sentence read aloud in the format; an empty voice leaves it to the
// server.
func smokeSpeechRequest(t *testing.T, speechModel, voice string, format SpeechFormat) SpeechRequest {
	t.Helper()
	return SpeechRequest{Model: speechModel, Input: readSmokeMedia(t).SpeechInput, Format: format, Voice: smokeNonEmpty(voice)}
}

// smokeSpeak is the speech check: smoke-media.json's sentence read aloud, which must come back as WAV. An empty voice
// leaves it to the server.
func smokeSpeak(t *testing.T, ctx context.Context, provider Provider, targetName, speechModel, voice string) *TokenUsage {
	t.Helper()
	generator, ok := provider.SpeechGenerator()
	if !ok {
		t.Fatalf("%s/speech: the provider gives out no speech generator", targetName)
	}
	req := smokeSpeechRequest(t, speechModel, voice, SpeechFormatWAV)
	resp, err := generator.GenerateSpeech(ctx, req)
	if err != nil {
		t.Fatalf("%s/speech: generate_speech failed: %v", targetName, err)
	}
	audio := resp.Audio
	if !strings.HasPrefix(strings.ToLower(resp.MediaType), "audio/") || len(audio) < 12 ||
		string(audio[:4]) != "RIFF" || string(audio[8:12]) != "WAVE" {
		t.Fatalf("%s/speech: not WAV: %v", targetName, resp)
	}
	return speechCallUsage(resp)
}

// smokeSpeakStream is the speech_stream check: the same sentence streamed as PCM, which must come as audio chunks and
// then one end chunk. An empty voice leaves it to the server.
func smokeSpeakStream(t *testing.T, ctx context.Context, provider Provider, targetName, speechModel, voice string) *TokenUsage {
	t.Helper()
	generator, ok := provider.SpeechGenerator()
	if !ok {
		t.Fatalf("%s/speech_stream: the provider gives out no speech generator", targetName)
	}
	req := smokeSpeechRequest(t, speechModel, voice, SpeechFormatPCM)
	stream, err := generator.GenerateSpeechStream(ctx, req)
	if err != nil {
		t.Fatalf("%s/speech_stream: generate_speech_stream failed: %v", targetName, err)
	}
	defer func() { _ = stream.Close() }()
	audioBytes := 0
	var end *SpeechEndChunk
	for chunk, err := range stream.All() {
		if err != nil {
			t.Fatalf("%s/speech_stream: the speech stream failed: %v", targetName, err)
		}
		switch c := chunk.(type) {
		case SpeechAudioChunk:
			if end != nil {
				t.Fatalf("%s/speech_stream: audio after the end chunk", targetName)
			}
			if !strings.HasPrefix(strings.ToLower(c.MediaType), "audio/") {
				t.Fatalf("%s/speech_stream: not audio: %s", targetName, c.MediaType)
			}
			audioBytes += len(c.Data)
		case SpeechEndChunk:
			end = &c
		default:
			t.Fatalf("%s/speech_stream: unhandled SpeechChunk: %T", targetName, chunk)
		}
	}
	if end == nil {
		t.Fatalf("%s/speech_stream: the stream has no end chunk", targetName)
	}
	if audioBytes == 0 {
		t.Fatalf("%s/speech_stream: the stream has no audio", targetName)
	}
	return speechCallUsage(&SpeechResponse{Usage: end.Usage})
}

func envTrimmed(key string) string {
	return strings.TrimSpace(os.Getenv(key))
}

func envOrDefault(key, fallback string) string {
	if v := envTrimmed(key); v != "" {
		return v
	}
	return fallback
}

func configuredLiveSmokeTargets() []liveSmokeTarget {
	var targets []liveSmokeTarget

	if key := envTrimmed("OPENAI_API_KEY"); key != "" {
		targets = append(targets, liveSmokeTarget{
			name:      "openai",
			profileID: "smoke-live-openai",
			kind:      ProviderKindOpenAI,
			model:     envOrDefault("SMOKE_OPENAI_MODEL", "gpt-6-luna"),
			apiKey:    key,
			baseURL:   envTrimmed("SMOKE_OPENAI_BASE_URL"),
		})
	}

	geminiKey := envTrimmed("GEMINI_API_KEY")
	if geminiKey == "" {
		geminiKey = envTrimmed("GOOGLE_API_KEY")
	}
	if geminiKey != "" {
		targets = append(targets, liveSmokeTarget{
			name:      "gemini",
			profileID: "smoke-live-gemini",
			kind:      ProviderKindGemini,
			model:     envOrDefault("SMOKE_GEMINI_MODEL", "gemini-3.5-flash-lite"),
			apiKey:    geminiKey,
			baseURL:   envTrimmed("SMOKE_GEMINI_BASE_URL"),
		})
	}

	if key := envTrimmed("ANTHROPIC_API_KEY"); key != "" {
		targets = append(targets, liveSmokeTarget{
			name:      "anthropic",
			profileID: "smoke-live-anthropic",
			kind:      ProviderKindAnthropic,
			model:     envOrDefault("SMOKE_ANTHROPIC_MODEL", "claude-haiku-5-5"),
			apiKey:    key,
			baseURL:   envTrimmed("SMOKE_ANTHROPIC_BASE_URL"),
		})
	}

	if key := envTrimmed("OPENROUTER_API_KEY"); key != "" {
		targets = append(targets, liveSmokeTarget{
			name:      "openrouter",
			profileID: "smoke-live-openrouter",
			kind:      ProviderKindOpenRouter,
			model:     envOrDefault("SMOKE_OPENROUTER_MODEL", "openai/gpt-6-luna"),
			apiKey:    key,
			baseURL:   envTrimmed("SMOKE_OPENROUTER_BASE_URL"),
		})
	}

	azKey := envTrimmed("AZURE_OPENAI_API_KEY")
	azEndpoint := envTrimmed("AZURE_OPENAI_ENDPOINT")
	azDeployment := envTrimmed("AZURE_OPENAI_DEPLOYMENT")
	if azKey != "" && azEndpoint != "" && azDeployment != "" {
		targets = append(targets, liveSmokeTarget{
			name:       "azure",
			profileID:  "smoke-live-azure",
			kind:       ProviderKindOpenAICompatible,
			model:      envOrDefault("SMOKE_AZURE_MODEL", azDeployment),
			apiKey:     azKey,
			baseURL:    azEndpoint,
			apiVersion: envOrDefault("SMOKE_AZURE_API_VERSION", "2025-04-01-preview"),
			deployment: azDeployment,
		})
	}

	compatBase := envTrimmed("SMOKE_COMPAT_BASE_URL")
	compatModel := envTrimmed("SMOKE_COMPAT_MODEL")
	if compatBase != "" && compatModel != "" {
		targets = append(targets, liveSmokeTarget{
			name:      "compat",
			profileID: "smoke-live-compat",
			kind:      ProviderKindOpenAICompatible,
			model:     compatModel,
			apiKey:    envTrimmed("SMOKE_COMPAT_API_KEY"),
			baseURL:   compatBase,
		})
	}

	systemOneBase := envTrimmed("SMOKE_SYSTEM_ONE_BASE_URL")
	systemOneModel := envTrimmed("SMOKE_SYSTEM_ONE_MODEL")
	if systemOneBase != "" && systemOneModel != "" {
		targets = append(targets, liveSmokeTarget{
			name:      "system_one",
			profileID: "smoke-live-system-one",
			kind:      ProviderKindSystemOne,
			model:     systemOneModel,
			apiKey:    envTrimmed("SMOKE_SYSTEM_ONE_API_KEY"),
			baseURL:   systemOneBase,
		})
	}

	return targets
}

// smokeLiveEdges are the edge checks of each live target that has them; azure and compat (both
// openai_compatible) and system_one have none.
var smokeLiveEdges = map[string]*smokeEdgeVendor{
	"anthropic":  &smokeAnthropicEdges,
	"openai":     &smokeOpenAIEdges,
	"gemini":     &smokeGeminiEdges,
	"openrouter": &smokeOpenRouterEdges,
}

// logNoLiveSmokeTargets says which variables configure a target, and fails when SMOKE_REQUIRE_ANY asks for one.
func logNoLiveSmokeTargets(t *testing.T) {
	t.Helper()
	t.Log("No live vendor smoke targets configured. Set environment variables to enable one or more vendors:")
	t.Log("  openai:     OPENAI_API_KEY (optional: SMOKE_OPENAI_MODEL, SMOKE_OPENAI_BASE_URL)")
	t.Log("  gemini:     GEMINI_API_KEY or GOOGLE_API_KEY (optional: SMOKE_GEMINI_MODEL, SMOKE_GEMINI_BASE_URL)")
	t.Log("  anthropic:  ANTHROPIC_API_KEY (optional: SMOKE_ANTHROPIC_MODEL, SMOKE_ANTHROPIC_BASE_URL)")
	t.Log("  openrouter: OPENROUTER_API_KEY (optional: SMOKE_OPENROUTER_MODEL, SMOKE_OPENROUTER_BASE_URL)")
	t.Log("  azure:      AZURE_OPENAI_API_KEY + AZURE_OPENAI_ENDPOINT + AZURE_OPENAI_DEPLOYMENT (optional: SMOKE_AZURE_API_VERSION, SMOKE_AZURE_MODEL)")
	t.Log("  compat:     SMOKE_COMPAT_BASE_URL + SMOKE_COMPAT_MODEL (optional: SMOKE_COMPAT_API_KEY, SMOKE_COMPAT_EMBEDDING_MODEL, SMOKE_COMPAT_TRANSCRIPTION_MODEL, SMOKE_COMPAT_SPEECH_MODEL)")
	t.Log("  system_one: SMOKE_SYSTEM_ONE_BASE_URL + SMOKE_SYSTEM_ONE_MODEL (optional: SMOKE_SYSTEM_ONE_API_KEY)")

	reqAny := strings.ToLower(envTrimmed("SMOKE_REQUIRE_ANY"))
	if reqAny == "1" || reqAny == "true" {
		t.Fatal("SMOKE_REQUIRE_ANY is set but no live vendor smoke targets are configured")
	}
}

// smokeVendor runs every check of one configured target against its live API.
func smokeVendor(t *testing.T, target liveSmokeTarget) {
	provider := newSmokeTargetProvider(t, target)
	// The recorder passes every call through and keeps the unary replies, so a passing
	// target leaves a cassette at no extra cost.
	recorder := NewRecordingProvider(provider)
	// Closing the recorder closes the provider, which wipes its copy of the key.
	defer recorder.Close()

	if target.name == "system_one" {
		// Decisions are not recorded, so this target leaves no cassette.
		runSmokeSystemOne(t, t.Context(), provider, target.name, target.model)
		if t.Failed() {
			t.Logf("[smoke] FAIL %s: see the failure above", target.name)
		}
		return
	}

	edges := smokeLiveEdges[target.name]
	runSmokeTarget(t, t.Context(), recorder, target.name, target.model, edges)
	if edges != nil && !t.Failed() {
		badKey := newSmokeBadKeyProvider(t, edges, envTrimmed(edges.baseURLEnv))
		defer badKey.Close()
		// Calls whose request carries an earlier reply, or a stream, go to the unwrapped provider.
		runSmokeEdges(t, t.Context(), smokeEdgeRun{
			vendor: edges, recorded: recorder, direct: provider, badKey: badKey, targetName: target.name, model: target.model,
		})
	}
	if target.name == "compat" && !t.Failed() {
		runSmokeCompatExtras(t, t.Context(), recorder, target.name, target.model)
	}
	if t.Failed() {
		t.Logf("[smoke] FAIL %s: see the failure above", target.name)
		return
	}
	writeSmokeCassette(t, recorder, target.name)
}

func TestLiveVendorSmoke(t *testing.T) {
	if os.Getenv("LLM_CLIENT_LIVE_SMOKE") != "1" {
		t.Skip("opt-in live vendor smoke test (run via just smoke-go)")
	}

	targets := configuredLiveSmokeTargets()
	if len(targets) == 0 {
		logNoLiveSmokeTargets(t)
		return
	}

	for _, target := range targets {
		t.Run(target.name, func(t *testing.T) { smokeVendor(t, target) })
	}
}
