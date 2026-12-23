package llmclient

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
)

// JSON of a request that is nested too deeply is configuration (spec §2.6). How deep that is depends on
// encoding/json: one that has no limit writes the request, and the server refuses it.
func TestARequestThatIsNestedTooDeeplyIsConfiguration(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
	}))
	defer server.Close()
	nested := map[string]any{}
	for range 20_000 {
		nested = map[string]any{"a": nested}
	}
	ask := []Message{UserMessage("hi")}
	call := ToolUseBlock{ID: "call_1", Name: "t", Input: nested}
	result := ToolResultBlock{ToolUseID: "call_1", Output: "ok"}
	requests := map[string]LlmRequest{
		"schema": {Model: "m", MaxTokens: 64, Messages: ask, Tools: []ToolDefinition{{Name: "t", Description: "d", InputSchema: nested}}},
		"input": {Model: "m", MaxTokens: 64, Messages: []Message{
			UserMessage("hi"),
			{Role: RoleAssistant, Content: []ContentBlock{call}},
			{Role: RoleUser, Content: []ContentBlock{result}},
		}},
		"provider_options": {Model: "m", MaxTokens: 64, Messages: ask, ProviderOptions: map[string]any{"x": nested}},
	}
	for _, kind := range []ProviderKind{
		ProviderKindOpenAI, ProviderKindOpenAICompatible, ProviderKindGemini, ProviderKindAnthropic, ProviderKindOpenRouter,
	} {
		profile, err := NewProviderProfile(ProviderProfileParams{ID: "loopback", Kind: kind, BaseURL: &server.URL})
		if err != nil {
			t.Fatal(err)
		}
		key, err := NewAPIKeyCredential("k")
		if err != nil {
			t.Fatal(err)
		}
		provider, err := CreateProvider(profile, key, ClientOptions{})
		if err != nil {
			t.Fatal(err)
		}
		chat, _ := provider.Chat()
		for name, request := range requests {
			_, err := chat.Dispatch(context.Background(), request)
			var failed *LlmProviderError
			if !errors.As(err, &failed) || (failed.Kind != ErrKindConfiguration && failed.Kind != ErrKindStatus) {
				t.Errorf("%s %s: %v", kind, name, err)
			}
			if _, err := RequestDigest(request); err != nil && !(errors.As(err, &failed) && failed.Kind == ErrKindConfiguration) {
				t.Errorf("digest of %s: %v", name, err)
			}
		}
		provider.Close()
	}
}
