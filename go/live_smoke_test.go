package llmclient

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

const (
	smokeSystemPrompt = "You are a concise test assistant."
	smokeToolOutput   = `{"city":"Oslo","temp_c":2,"condition":"clear"}`
)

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
	case FinishReasonToolUse:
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
	for i := 1; i <= 40; i++ {
		fmt.Fprintf(&b, "Entry %d: alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike.\n", i)
	}
	b.WriteString("Reply with exactly the single word OK.")
	return b.String()
}

// runSmokeTarget runs the smoke checks in order against any LlmProvider; promptCache adds the
// prompt_cache check before list_models.
func runSmokeTarget(t *testing.T, ctx context.Context, provider LlmProvider, targetName, model string, promptCache bool) {
	t.Helper()

	textReq := LlmRequest{
		Model: model,
		Messages: []Message{
			SystemMessage(smokeSystemPrompt),
			UserMessage("Reply with exactly the single word PONG."),
		},
		MaxTokens: 64,
	}

	t.Run("unary_text", func(t *testing.T) {
		resp, err := provider.Dispatch(ctx, textReq)
		if err != nil {
			t.Fatalf("%s/unary_text: dispatch failed: %v", targetName, err)
		}
		if strings.TrimSpace(resp.ModelID) == "" {
			t.Fatalf("%s/unary_text: expected non-empty ModelID", targetName)
		}
		text := strings.TrimSpace(concatTextBlocks(resp.Content))
		if text == "" {
			t.Fatalf("%s/unary_text: expected non-empty text response", targetName)
		}
		if resp.Usage.InputTokens == 0 || resp.Usage.OutputTokens == 0 {
			t.Fatalf("%s/unary_text: expected positive token usage, got in=%d out=%d",
				targetName, resp.Usage.InputTokens, resp.Usage.OutputTokens)
		}
		assertTextFinishReason(t, targetName, "unary_text", resp.FinishReason)
		logSmokeOK(t, targetName, model, "unary_text", resp.Usage)
	})

	// A failed check ends the target: the calls after it would cost money and show nothing new.
	if t.Failed() {
		return
	}
	t.Run("stream_text", func(t *testing.T) {
		stream, err := provider.DispatchStream(ctx, textReq)
		if err != nil {
			t.Fatalf("%s/stream_text: dispatch stream failed: %v", targetName, err)
		}
		defer stream.Close()

		agg := NewStreamAggregator()
		textDeltaChunks := 0
		for chunk, err := range stream.All() {
			if err != nil {
				t.Fatalf("%s/stream_text: stream error: %v", targetName, err)
			}
			if _, ok := chunk.(TextDeltaChunk); ok {
				textDeltaChunks++
			}
			if err := agg.Push(chunk); err != nil {
				t.Fatalf("%s/stream_text: aggregator push failed: %v", targetName, err)
			}
		}
		if err := stream.Close(); err != nil {
			t.Fatalf("%s/stream_text: stream close failed: %v", targetName, err)
		}

		resp, err := agg.Finalize()
		if err != nil {
			t.Fatalf("%s/stream_text: aggregator finalize failed: %v", targetName, err)
		}
		if textDeltaChunks < 1 {
			t.Fatalf("%s/stream_text: expected >= 1 TextDeltaChunk, got %d", targetName, textDeltaChunks)
		}
		if strings.TrimSpace(resp.ModelID) == "" {
			t.Fatalf("%s/stream_text: expected non-empty ModelID", targetName)
		}
		text := strings.TrimSpace(concatTextBlocks(resp.Content))
		if text == "" {
			t.Fatalf("%s/stream_text: expected non-empty text response", targetName)
		}
		assertTextFinishReason(t, targetName, "stream_text", resp.FinishReason)
		logSmokeOK(t, targetName, model, "stream_text", resp.Usage)
	})

	// A failed check ends the target: the calls after it would cost money and show nothing new.
	if t.Failed() {
		return
	}
	t.Run("tool_roundtrip", func(t *testing.T) {
		getWeather := smokeWeatherTool()
		turn1Req := LlmRequest{
			Model: model,
			Messages: []Message{
				SystemMessage(smokeSystemPrompt),
				UserMessage("Use the get_weather tool to check the weather in Oslo."),
			},
			MaxTokens: 256,
			Tools:     []ToolDefinition{getWeather},
			// Auto, not forced: some models (Claude Opus 5.5, Fable 5.2) refuse a forced tool choice, and the prompt asks for the tool.
			ToolChoice: ToolChoiceAuto{},
		}
		turn1Resp, err := provider.Dispatch(ctx, turn1Req)
		if err != nil {
			t.Fatalf("%s/tool_roundtrip: turn 1 dispatch failed: %v", targetName, err)
		}

		var toolUses []ToolUseBlock
		for _, block := range turn1Resp.Content {
			if tu, ok := block.(ToolUseBlock); ok {
				toolUses = append(toolUses, tu)
			}
		}
		if len(toolUses) == 0 {
			t.Fatalf("%s/tool_roundtrip: turn 1 returned no ToolUseBlock", targetName)
		}
		matchedWeather := false
		for _, tu := range toolUses {
			if strings.TrimSpace(tu.ID) == "" {
				t.Fatalf("%s/tool_roundtrip: ToolUseBlock has empty ID", targetName)
			}
			if tu.Input == nil {
				t.Fatalf("%s/tool_roundtrip: ToolUseBlock %q has nil Input", targetName, tu.ID)
			}
			if tu.Name == "get_weather" {
				matchedWeather = true
			}
		}
		if !matchedWeather {
			t.Fatalf("%s/tool_roundtrip: turn 1 did not invoke get_weather", targetName)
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
			Model: model,
			Messages: []Message{
				SystemMessage(smokeSystemPrompt),
				UserMessage("Use the get_weather tool to check the weather in Oslo."),
				{Role: RoleAssistant, Content: turn1Resp.Content},
				{Role: RoleUser, Content: toolResults},
			},
			MaxTokens:  128,
			Tools:      []ToolDefinition{getWeather},
			ToolChoice: ToolChoiceNone{},
		}
		turn2Resp, err := provider.Dispatch(ctx, turn2Req)
		if err != nil {
			t.Fatalf("%s/tool_roundtrip: turn 2 dispatch failed: %v", targetName, err)
		}
		text := strings.TrimSpace(concatTextBlocks(turn2Resp.Content))
		if text == "" {
			t.Fatalf("%s/tool_roundtrip: turn 2 returned empty text", targetName)
		}
		assertTextFinishReason(t, targetName, "tool_roundtrip", turn2Resp.FinishReason)
		logSmokeOK(t, targetName, model, "tool_roundtrip", turn1Resp.Usage, turn2Resp.Usage)
	})

	// A failed check ends the target: the calls after it would cost money and show nothing new.
	if t.Failed() {
		return
	}
	t.Run("structured_output", func(t *testing.T) {
		req := LlmRequest{
			Model: model,
			Messages: []Message{
				SystemMessage(smokeSystemPrompt),
				UserMessage("Return JSON with ok set to true and answer set to 42."),
			},
			MaxTokens: 128,
			ResponseFormat: ResponseFormatJSONSchema{
				Name:   "smoke_answer",
				Schema: smokeStructuredSchema(),
			},
		}
		resp, err := provider.Dispatch(ctx, req)
		if err != nil {
			t.Fatalf("%s/structured_output: dispatch failed: %v", targetName, err)
		}
		rawText := strings.TrimSpace(concatTextBlocks(resp.Content))
		if rawText == "" {
			t.Fatalf("%s/structured_output: expected non-empty JSON text", targetName)
		}

		dec := json.NewDecoder(strings.NewReader(rawText))
		dec.UseNumber()
		var obj map[string]any
		if err := dec.Decode(&obj); err != nil {
			t.Fatalf("%s/structured_output: response %q is not a JSON object: %v", targetName, rawText, err)
		}
		if obj == nil {
			t.Fatalf("%s/structured_output: response %q decoded to nil JSON object", targetName, rawText)
		}
		var trailing any
		if err := dec.Decode(&trailing); err != io.EOF {
			t.Fatalf("%s/structured_output: unexpected trailing tokens in %q", targetName, rawText)
		}
		okVal, okIsBool := obj["ok"].(bool)
		if !okIsBool || !okVal {
			t.Fatalf("%s/structured_output: expected ok=true, got %#v in %q", targetName, obj["ok"], rawText)
		}
		numVal, answerIsNum := obj["answer"].(json.Number)
		if !answerIsNum {
			t.Fatalf("%s/structured_output: expected numeric answer=42, got %#v in %q", targetName, obj["answer"], rawText)
		}
		intVal, err := numVal.Int64()
		if err != nil || intVal != 42 {
			t.Fatalf("%s/structured_output: expected answer=42, got %q in %q", targetName, numVal.String(), rawText)
		}
		logSmokeOK(t, targetName, model, "structured_output", resp.Usage)
	})

	// prompt_cache, for anthropic only: the one vendor whose wire the flag changes. The same
	// request twice; the second reads the prompt the first wrote to the cache.
	if promptCache && !t.Failed() {
		t.Run("prompt_cache", func(t *testing.T) {
			req := LlmRequest{
				Model:         model,
				Messages:      []Message{SystemMessage(smokeSystemPrompt), UserMessage(smokeCachePrompt())},
				MaxTokens:     16,
				PromptCaching: true,
			}
			first, err := provider.Dispatch(ctx, req)
			if err != nil {
				t.Fatalf("%s/prompt_cache: call 1 failed: %v", targetName, err)
			}
			second, err := provider.Dispatch(ctx, req)
			if err != nil {
				t.Fatalf("%s/prompt_cache: call 2 failed: %v", targetName, err)
			}
			cached := second.Usage.CachedTokens
			if cached == 0 || cached > second.Usage.InputTokens {
				t.Fatalf("%s/prompt_cache: expected 0 < cached_tokens <= input_tokens on call 2, got cached=%d input=%d",
					targetName, cached, second.Usage.InputTokens)
			}
			logSmokeOK(t, targetName, model, "prompt_cache", first.Usage, second.Usage)
		})
	}

	// A failed check ends the target: the calls after it would cost money and show nothing new.
	if t.Failed() {
		return
	}
	t.Run("list_models", func(t *testing.T) {
		models, err := provider.ListModels(ctx)
		if err != nil {
			t.Fatalf("%s/list_models: failed: %v", targetName, err)
		}
		if len(models) == 0 {
			t.Fatalf("%s/list_models: returned no models", targetName)
		}
		for _, info := range models {
			if strings.TrimSpace(info.ID) == "" {
				t.Fatalf("%s/list_models: returned an empty id", targetName)
			}
			if len(info.Capabilities) == 0 {
				t.Fatalf("%s/list_models: %q has no capabilities", targetName, info.ID)
			}
		}
		t.Logf("[smoke] target=%s model=%s check=list_models ok models=%d", targetName, model, len(models))
	})
}

// logSmokeOK reports a passed check with the tokens of its calls, in the line every runner prints.
func logSmokeOK(t *testing.T, targetName, model, check string, usages ...TokenUsage) {
	t.Helper()
	var in, out, cached uint64
	for _, u := range usages {
		in += u.InputTokens
		out += u.OutputTokens
		cached += u.CachedTokens
	}
	extra := ""
	if check == "prompt_cache" {
		extra = fmt.Sprintf(" cached_tokens=%d", cached)
	}
	t.Logf("[smoke] target=%s model=%s check=%s ok input_tokens=%d output_tokens=%d%s", targetName, model, check, in, out, extra)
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

	type selftestCase struct {
		scenarioID string
		profileID  string
		kind       ProviderKind
		model      string
		apiKey     string
		apiVersion string
		deployment string
	}

	cases := []selftestCase{
		{
			scenarioID: "smoke/openai",
			profileID:  "smoke-openai",
			kind:       ProviderKindOpenAI,
			model:      "gpt-6-luna",
			apiKey:     "sk-smoke-openai",
		},
		{
			scenarioID: "smoke/gemini",
			profileID:  "smoke-gemini",
			kind:       ProviderKindGemini,
			model:      "gemini-3.5-flash-lite",
			apiKey:     "AIza-smoke-gemini",
		},
		{
			scenarioID: "smoke/anthropic",
			profileID:  "smoke-anthropic",
			kind:       ProviderKindAnthropic,
			model:      "claude-sonnet-4-6",
			apiKey:     "sk-ant-smoke",
		},
		{
			scenarioID: "smoke/openrouter",
			profileID:  "smoke-openrouter",
			kind:       ProviderKindOpenRouter,
			model:      "openai/gpt-6-luna",
			apiKey:     "sk-or-smoke",
		},
		{
			scenarioID: "smoke/azure",
			profileID:  "smoke-azure",
			kind:       ProviderKindOpenAICompatible,
			model:      "gpt-6-luna",
			apiKey:     "az-smoke-key",
			apiVersion: "2025-04-01-preview",
			deployment: "gpt-6-luna",
		},
		{
			scenarioID: "smoke/compat",
			profileID:  "smoke-compat",
			kind:       ProviderKindOpenAICompatible,
			model:      "llama3.3",
		},
	}

	for _, sc := range cases {
		t.Run(sc.scenarioID, func(t *testing.T) {
			beginBody, err := json.Marshal(map[string]string{"scenario_id": sc.scenarioID})
			if err != nil {
				t.Fatalf("marshal begin body: %v", err)
			}
			resp, err := httpClient.Post(serverURL+"/__tck/session", "application/json", bytes.NewReader(beginBody))
			if err != nil {
				t.Fatalf("begin session %s: %v", sc.scenarioID, err)
			}
			defer resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("begin session %s: unexpected status %d", sc.scenarioID, resp.StatusCode)
			}
			var begin map[string]any
			if err := json.NewDecoder(resp.Body).Decode(&begin); err != nil {
				t.Fatalf("decode begin session %s: %v", sc.scenarioID, err)
			}
			sid, _ := jsonString(begin, "session_id")
			baseURL, _ := jsonString(begin, "base_url")
			if sid == "" || baseURL == "" {
				t.Fatalf("begin session %s: missing session_id or base_url: %v", sc.scenarioID, begin)
			}

			var cred *ProviderCredential
			if sc.apiKey != "" {
				c, err := NewAPIKeyCredential(sc.apiKey)
				if err != nil {
					t.Fatalf("NewAPIKeyCredential(%s): %v", sc.scenarioID, err)
				}
				cred = c
				defer cred.Close()
			}

			var apiVer, dep *string
			if sc.apiVersion != "" {
				v := sc.apiVersion
				apiVer = &v
			}
			if sc.deployment != "" {
				d := sc.deployment
				dep = &d
			}

			profile, err := NewProviderProfile(ProviderProfileParams{
				ID:         sc.profileID,
				Kind:       sc.kind,
				BaseURL:    &baseURL,
				APIVersion: apiVer,
				Deployment: dep,
			})
			if err != nil {
				t.Fatalf("NewProviderProfile(%s): %v", sc.scenarioID, err)
			}

			provider, err := CreateProvider(profile, cred, DefaultClientOptions())
			if err != nil {
				t.Fatalf("CreateProvider(%s): %v", sc.scenarioID, err)
			}
			defer provider.Close()

			ctx, cancel := context.WithTimeout(t.Context(), 60*time.Second)
			defer cancel()
			runSmokeTarget(t, ctx, provider, sc.scenarioID, sc.model, sc.kind == ProviderKindAnthropic)

			verifyResp, err := httpClient.Post(serverURL+"/__tck/session/"+sid+"/verify", "application/json", nil)
			if err != nil {
				t.Fatalf("verify session %s: %v", sc.scenarioID, err)
			}
			defer verifyResp.Body.Close()
			var verify map[string]any
			if err := json.NewDecoder(verifyResp.Body).Decode(&verify); err != nil {
				t.Fatalf("decode verify session %s: %v", sc.scenarioID, err)
			}
			if okVal, _ := verify["ok"].(bool); !okVal {
				t.Fatalf("tck/server wire verification failed for %s: %v", sc.scenarioID, verify)
			}
		})
	}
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

	return targets
}

func TestLiveVendorSmoke(t *testing.T) {
	if os.Getenv("LLM_CLIENT_LIVE_SMOKE") != "1" {
		t.Skip("opt-in live vendor smoke test (run via just smoke-go)")
	}

	targets := configuredLiveSmokeTargets()
	if len(targets) == 0 {
		t.Log("No live vendor smoke targets configured. Set environment variables to enable one or more vendors:")
		t.Log("  openai:     OPENAI_API_KEY (optional: SMOKE_OPENAI_MODEL, SMOKE_OPENAI_BASE_URL)")
		t.Log("  gemini:     GEMINI_API_KEY or GOOGLE_API_KEY (optional: SMOKE_GEMINI_MODEL, SMOKE_GEMINI_BASE_URL)")
		t.Log("  anthropic:  ANTHROPIC_API_KEY (optional: SMOKE_ANTHROPIC_MODEL, SMOKE_ANTHROPIC_BASE_URL)")
		t.Log("  openrouter: OPENROUTER_API_KEY (optional: SMOKE_OPENROUTER_MODEL, SMOKE_OPENROUTER_BASE_URL)")
		t.Log("  azure:      AZURE_OPENAI_API_KEY + AZURE_OPENAI_ENDPOINT + AZURE_OPENAI_DEPLOYMENT (optional: SMOKE_AZURE_API_VERSION, SMOKE_AZURE_MODEL)")
		t.Log("  compat:     SMOKE_COMPAT_BASE_URL + SMOKE_COMPAT_MODEL (optional: SMOKE_COMPAT_API_KEY)")

		reqAny := strings.ToLower(envTrimmed("SMOKE_REQUIRE_ANY"))
		if reqAny == "1" || reqAny == "true" {
			t.Fatal("SMOKE_REQUIRE_ANY is set but no live vendor smoke targets are configured")
		}
		return
	}

	for _, target := range targets {
		t.Run(target.name, func(t *testing.T) {
			var cred *ProviderCredential
			if target.apiKey != "" {
				c, err := NewAPIKeyCredential(target.apiKey)
				if err != nil {
					t.Fatalf("NewAPIKeyCredential(%s): %v", target.name, err)
				}
				cred = c
				defer cred.Close()
			}

			var baseURL, apiVer, dep *string
			if target.baseURL != "" {
				u := target.baseURL
				baseURL = &u
			}
			if target.apiVersion != "" {
				v := target.apiVersion
				apiVer = &v
			}
			if target.deployment != "" {
				d := target.deployment
				dep = &d
			}

			profile, err := NewProviderProfile(ProviderProfileParams{
				ID:         target.profileID,
				Kind:       target.kind,
				BaseURL:    baseURL,
				APIVersion: apiVer,
				Deployment: dep,
			})
			if err != nil {
				t.Fatalf("NewProviderProfile(%s): %v", target.name, err)
			}

			provider, err := CreateProvider(profile, cred, DefaultClientOptions())
			if err != nil {
				t.Fatalf("CreateProvider(%s): %v", target.name, err)
			}
			// The recorder passes every call through and keeps the unary replies, so a passing
			// target leaves a cassette at no extra cost.
			recorder := NewRecordingProvider(provider)
			// Closing the recorder closes the provider, which wipes its copy of the key.
			defer recorder.Close()

			runSmokeTarget(t, t.Context(), recorder, target.name, target.model, target.name == "anthropic")
			if t.Failed() {
				t.Logf("[smoke] FAIL %s: see the failure above", target.name)
				return
			}
			writeSmokeCassette(t, recorder, target.name)
		})
	}
}
