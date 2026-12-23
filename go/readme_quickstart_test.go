package llmclient_test

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"testing"

	llmclient "github.com/descoped/llm-client/go"
)

// Compile-checked versions of the go/README.md snippets (the README shortens them: no imports, no main).

func readmeQuickstartUnary(ctx context.Context) error {
	prov, err := llmclient.OpenAI(os.Getenv("OPENAI_API_KEY"))
	if err != nil {
		return err
	}
	defer prov.Close()

	chat, ok := prov.Chat()
	if !ok {
		return errors.New("the provider has no chat")
	}
	resp, err := chat.Dispatch(ctx, llmclient.LlmRequest{
		Model: "gpt-6-luna",
		Messages: []llmclient.Message{
			llmclient.SystemMessage("Answer concisely."),
			llmclient.UserMessage("What is the capital of Norway?"),
		},
		MaxTokens: 64,
	})
	if err != nil {
		return err
	}
	fmt.Println(resp.Text())
	return nil
}

func readmeQuickstartFactories() error {
	// Local Ollama / vLLM keyless loopback (pass "" as apiKey):
	local, err := llmclient.OpenAICompatible("http://127.0.0.1:11434", "")
	if err != nil {
		return err
	}
	defer local.Close()

	// Gemini Developer API or Anthropic:
	gemini, err := llmclient.Gemini(os.Getenv("GEMINI_API_KEY"))
	if err != nil {
		return err
	}
	defer gemini.Close()

	claude, err := llmclient.Anthropic(os.Getenv("ANTHROPIC_API_KEY"))
	if err != nil {
		return err
	}
	defer claude.Close()
	return nil
}

func readmeQuickstartStream(ctx context.Context, chat llmclient.Chat) error {
	stream, err := chat.DispatchStream(ctx, llmclient.LlmRequest{
		Model:     "gemini-3.5-flash-lite",
		Messages:  []llmclient.Message{llmclient.UserMessage("Stream a haiku about Oslo.")},
		MaxTokens: 128,
	})
	if err != nil {
		return err
	}

	resp, err := llmclient.CollectStream(stream, func(chunk llmclient.StreamingChunk) {
		if td, ok := chunk.(llmclient.TextDeltaChunk); ok {
			fmt.Print(td.Text)
		}
	})
	if err != nil {
		return err
	}
	if u := resp.Usage; u != nil && u.InputTokens != nil && u.OutputTokens != nil {
		fmt.Printf("\nusage: in=%d out=%d\n", *u.InputTokens, *u.OutputTokens)
	}
	return nil
}

func readmeQuickstartMultiTurnToolReplay(ctx context.Context, chat llmclient.Chat) error {
	messages := []llmclient.Message{
		llmclient.UserMessage("Weather in Oslo and Bergen?"),
	}
	tools := []llmclient.ToolDefinition{
		{
			Name:        "get_weather",
			Description: "Fetch current weather for a city",
			InputSchema: map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"required":             []string{"city"},
				"properties": map[string]any{
					"city": map[string]any{"type": "string"},
				},
			},
		},
	}

	turn1, err := chat.Dispatch(ctx, llmclient.LlmRequest{
		Model:      "claude-sonnet-4-6",
		Messages:   messages,
		MaxTokens:  256,
		Tools:      tools,
		ToolChoice: llmclient.ToolChoiceAuto{},
	})
	if err != nil {
		return err
	}

	messages = append(messages, turn1.ToAssistantMessage())
	if uses := turn1.ToolUses(); len(uses) > 0 {
		results := make([]llmclient.ToolResultBlock, 0, len(uses))
		for _, call := range uses {
			results = append(results, llmclient.ToolResultBlock{
				ToolUseID: call.ID,
				Output:    `{"temp_c":4}`,
				IsError:   false,
			})
		}
		toolTurn, err := llmclient.ToolResultsMessage(results...)
		if err != nil {
			return err
		}
		messages = append(messages, toolTurn)

		turn2, err := chat.Dispatch(ctx, llmclient.LlmRequest{
			Model:     "claude-sonnet-4-6",
			Messages:  messages,
			MaxTokens: 256,
			Tools:     tools,
		})
		if err != nil {
			return err
		}
		fmt.Println(turn2.Text())
	}
	return nil
}

func readmeQuickstartStructuredOutput(ctx context.Context, chat llmclient.Chat) error {
	type Location struct {
		City    string `json:"city"`
		Country string `json:"country"`
	}

	schema := map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"required":             []string{"city", "country"},
		"properties": map[string]any{
			"city":    map[string]any{"type": "string"},
			"country": map[string]any{"type": "string"},
		},
	}

	resp, err := chat.Dispatch(ctx, llmclient.LlmRequest{
		Model:     "gpt-6-luna",
		Messages:  []llmclient.Message{llmclient.UserMessage("Return Oslo as JSON.")},
		MaxTokens: 128,
		ResponseFormat: llmclient.ResponseFormatJSONSchema{
			Name:   "location",
			Schema: schema,
		},
	})
	if err != nil {
		return err
	}

	var loc Location
	if err := resp.DecodeJSON(&loc); err != nil {
		return err
	}
	fmt.Printf("%s, %s\n", loc.City, loc.Country)
	return nil
}

func readmeQuickstartListModels(ctx context.Context, prov llmclient.Provider) error {
	models, err := prov.ListModels(ctx)
	if err != nil {
		return err
	}
	for _, m := range models {
		fmt.Println(m.ID, m.InputModalities, m.ReasoningEfforts) // nil: not published
	}
	return nil
}

func readmeQuickstartDecide(ctx context.Context, prov llmclient.Provider) error {
	decider, ok := prov.Decider()
	if !ok {
		return errors.New("the provider has no decider")
	}
	resp, err := decider.Decide(ctx, llmclient.DecisionRequest{
		Model: "laya",
		State: llmclient.TextState{Text: "My parcel arrived broken and I want my money back."},
		Questions: []llmclient.Question{
			llmclient.YesNoQuestion{ID: "refund", Instructions: "Does the customer ask for a refund?"},
			llmclient.ChoiceQuestion{ID: "topic", Instructions: "What is the message about?",
				Options: []llmclient.ChoiceOption{{Name: "delivery"}, {Name: "billing"}, {Name: "other"}}},
			llmclient.ScoreQuestion{ID: "urgency", Instructions: "How urgent is it?",
				Levels: []string{"low", "medium", "high"}},
		},
	})
	if err != nil {
		return err
	}
	for _, answer := range resp.Answers {
		switch a := answer.(type) {
		case llmclient.YesNoAnswer:
			if a.Probability != nil {
				fmt.Println(a.ID, *a.Probability)
			}
		case llmclient.ChoiceAnswer:
			if a.Choice != nil {
				fmt.Println(a.ID, *a.Choice, a.Probabilities)
			}
		case llmclient.ScoreAnswer:
			if a.Score != nil {
				fmt.Println(a.ID, *a.Score, a.Probabilities)
			}
		case llmclient.RefusedAnswer:
			fmt.Println(a.ID, "refused")
		}
	}
	return nil
}

func readmeQuickstartCassette(ctx context.Context, prov llmclient.Provider, req llmclient.LlmRequest) error {
	recorder := llmclient.NewRecordingProvider(prov)
	defer recorder.Close()

	recorded, _ := recorder.Chat() // prov's chat, whose unary replies the recorder keeps
	liveResp, err := recorded.Dispatch(ctx, req)
	if err != nil {
		return err
	}
	cassette := recorder.IntoCassette("weather-check")

	// Replay deterministically offline using RFC 8785 (JCS) SHA-256 request digests:
	replayer := llmclient.NewReplayProvider(llmclient.ProviderKindOpenAI, cassette)
	defer replayer.Close()
	replay, _ := replayer.Chat() // a ReplayProvider always has one
	replayed, err := replay.Dispatch(ctx, req)
	if err != nil {
		return err
	}
	fmt.Println(liveResp.Text(), replayed.Text())
	return nil
}

func readmeQuickstartMultiProviderRouting(apiKey string) (string, string, error) {
	openaiProfile, err := llmclient.NewProviderProfile(llmclient.ProviderProfileParams{
		ID:   "openai-prod",
		Kind: llmclient.ProviderKindOpenAI,
	})
	if err != nil {
		return "", "", err
	}

	anthropicProfile, err := llmclient.NewProviderProfile(llmclient.ProviderProfileParams{
		ID:   "anthropic-prod",
		Kind: llmclient.ProviderKindAnthropic,
	})
	if err != nil {
		return "", "", err
	}

	catalog := []llmclient.ModelSpec{
		{
			Provider:      "openai",
			ID:            "gpt-6-luna",
			ContextWindow: 200000,
			MaxOutput:     16384,
			Capabilities:  llmclient.NewChatCapabilitySet(llmclient.CapabilityStreaming, llmclient.CapabilityToolUse),
		},
		{
			Provider:      "anthropic",
			ID:            "claude-sonnet-4-6",
			ContextWindow: 200000,
			MaxOutput:     16384,
			Capabilities:  llmclient.NewChatCapabilitySet(llmclient.CapabilityStreaming, llmclient.CapabilityToolUse),
		},
	}

	profiles := []*llmclient.ProviderProfile{openaiProfile, anthropicProfile}
	if err := llmclient.RefuseAmbiguousRoutes(catalog, profiles); err != nil {
		return "", "", err
	}

	route, err := llmclient.ResolveModelRoute("claude-sonnet-4-6", catalog, profiles)
	if err != nil {
		return "", "", err
	}

	cred, err := llmclient.NewAPIKeyCredential(apiKey)
	if err != nil {
		return "", "", err
	}
	defer cred.Close()

	routedProv, err := llmclient.CreateProvider(anthropicProfile, cred, llmclient.DefaultClientOptions())
	if err != nil {
		return "", "", err
	}
	defer routedProv.Close()
	return route.ProfileID, route.CanonicalModel, nil
}

func readmeRetryParams() error {
	params := llmclient.DefaultRetryParams()
	params.MaxRetries = 2
	policy, err := llmclient.NewRateLimitRetry(params)
	if err != nil {
		return err
	}
	opts := llmclient.DefaultClientOptions()
	opts.RetryPolicy = policy
	prov, err := llmclient.OpenAI(os.Getenv("OPENAI_API_KEY"), llmclient.WithClientOptions(opts))
	if err != nil {
		return err
	}
	return prov.Close()
}

func TestReadmeQuickstartSnippetsCompileAndRun(t *testing.T) {
	// Reference compile-only functions so go vet/unused checks keep them live.
	_ = readmeQuickstartUnary
	_ = readmeQuickstartFactories
	_ = readmeQuickstartStream
	_ = readmeQuickstartMultiTurnToolReplay
	_ = readmeRetryParams

	// Execute deterministic offline snippets against a local loopback server.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/v1/systemone":
			_, _ = w.Write([]byte(`{"model":"laya","answers":{
				"refund":{"type":"noul","noul":0.97},
				"topic":{"type":"choice","choice":"delivery","probabilities":{"delivery":0.8,"billing":0.15,"other":0.05}},
				"urgency":{"type":"score","score":1.4,"probabilities":{"0":0.2,"1":0.2,"2":0.6}}}}`))
		case "/v1/models":
			_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"gpt-6-luna"}]}`))
		case "/v1/responses":
			_, _ = w.Write([]byte(`{
				"id": "resp_readme",
				"model": "gpt-6-luna",
				"status": "completed",
				"output": [
					{
						"type": "message",
						"role": "assistant",
						"content": [{"type": "output_text", "text": "{\"city\":\"Oslo\",\"country\":\"Norway\"}"}]
					}
				],
				"usage": {"input_tokens": 5, "output_tokens": 7}
			}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	prov, err := llmclient.OpenAI("sk-readme-test", llmclient.WithBaseURL(srv.URL))
	if err != nil {
		t.Fatalf("OpenAI: %v", err)
	}
	defer prov.Close()

	ctx := context.Background()
	chat, ok := prov.Chat()
	if !ok {
		t.Fatal("OpenAI gives out no chat")
	}
	if err := readmeQuickstartStructuredOutput(ctx, chat); err != nil {
		t.Fatalf("structured output snippet failed: %v", err)
	}
	if err := readmeQuickstartListModels(ctx, prov); err != nil {
		t.Fatalf("list models snippet failed: %v", err)
	}
	if err := readmeQuickstartCassette(ctx, prov, llmclient.LlmRequest{
		Model:     "gpt-6-luna",
		Messages:  []llmclient.Message{llmclient.UserMessage("Return Oslo as JSON.")},
		MaxTokens: 64,
	}); err != nil {
		t.Fatalf("cassette snippet failed: %v", err)
	}

	decisions, err := llmclient.SystemOne("", llmclient.WithBaseURL(srv.URL))
	if err != nil {
		t.Fatalf("SystemOne: %v", err)
	}
	defer decisions.Close()
	if err := readmeQuickstartDecide(ctx, decisions); err != nil {
		t.Fatalf("decide snippet failed: %v", err)
	}

	profileID, canonicalModel, err := readmeQuickstartMultiProviderRouting("sk-ant-readme-test")
	if err != nil {
		t.Fatalf("multi-provider routing snippet failed: %v", err)
	}
	if profileID != "anthropic-prod" || canonicalModel != "claude-sonnet-4-6" {
		t.Fatalf("unexpected route result: profile=%q model=%q", profileID, canonicalModel)
	}
}
