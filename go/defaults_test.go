package llmclient

import (
	"errors"
	"maps"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// What the chat of each kind advertises when the caller says nothing (spec §2.5).
func TestEveryKindAdvertisesItsOwnCapabilities(t *testing.T) {
	every := "streaming tool_use structured_outputs multiple_opening_system_messages"
	apiKey := func() (*ProviderCredential, error) { return NewAPIKeyCredential("k") }
	token := "token"
	vertex := func() (*ProviderCredential, error) { return NewGCPADCCredential("project", "global", &token) }
	for _, tc := range []struct {
		kind       ProviderKind
		credential func() (*ProviderCredential, error)
		more       string
	}{
		{"openai", apiKey, "prompt_caching web_search code_execution file_search mcp tool_search computer_use " +
			"later_system_message"},
		{"openai_compatible", apiKey, "later_system_message"},
		{"gemini", apiKey, "prompt_caching web_search web_fetch code_execution file_search mcp computer_use"},
		{"gemini", vertex, "prompt_caching web_search web_fetch code_execution file_search computer_use"},
		{"anthropic", apiKey, "prompt_caching web_search web_fetch code_execution mcp tool_search computer_use " +
			"later_system_message"},
		{"openrouter", apiKey, "web_search web_fetch later_system_message"},
	} {
		kind := tc.kind
		params := ProviderProfileParams{ID: "p", Kind: kind}
		if kind == ProviderKindOpenAICompatible {
			loopback := "http://127.0.0.1:1"
			params.BaseURL = &loopback
		}
		profile, err := NewProviderProfile(params)
		if err != nil {
			t.Fatal(err)
		}
		credential, err := tc.credential()
		if err != nil {
			t.Fatal(err)
		}
		provider, err := CreateProvider(profile, credential, DefaultClientOptions())
		if err != nil {
			t.Fatal(err)
		}
		var got []string
		for capability := range maps.Keys(chatOf(t, provider).Capabilities()) {
			got = append(got, string(capability))
		}
		want := strings.Fields(every + " " + tc.more)
		slices.Sort(got)
		slices.Sort(want)
		if !slices.Equal(got, want) {
			t.Errorf("%s with %s advertises %q, want %q", kind, credential.AuthMode(), got, want)
		}
		provider.Close()
	}
}

// The refusal of a plain http:// address names the address as the caller wrote it (spec §2.3).
func TestInsecureBaseURLIsNamedInItsError(t *testing.T) {
	url := "http://Models.example.com/v1/"
	_, err := NewProviderProfile(ProviderProfileParams{ID: "p", Kind: ProviderKindOpenAICompatible, BaseURL: &url})
	var pe *ProfileError
	if !errors.As(err, &pe) || pe.Kind != ProfileErrInsecureBaseURL || pe.URL != url {
		t.Fatalf("got %v, want insecure_base_url of %s", err, url)
	}
}

// At least 128 random bits in letters and digits, new for every form (spec §7.3).
func TestEveryFormHasARandomBoundary(t *testing.T) {
	var boundaries []string
	for range 2 {
		body, err := formCallBody([]formField{{name: "model", value: "m"}}, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		boundaries = append(boundaries, strings.TrimPrefix(body.contentType, "multipart/form-data; boundary="))
	}
	if boundaries[0] == boundaries[1] || !regexp.MustCompile("^[0-9A-Za-z]{32,}$").MatchString(boundaries[0]) {
		t.Fatalf("boundaries %q", boundaries)
	}
}

// A refused key of ProviderOptions is named, never its value (spec §7).
func TestRefusedProviderOptionIsNamedWithoutItsValue(t *testing.T) {
	provider, err := OpenAICompatible("http://127.0.0.1:1", "")
	if err != nil {
		t.Fatal(err)
	}
	defer provider.Close()
	request := pingRequest()
	request.ProviderOptions = map[string]any{"messages": []any{map[string]any{"content": "s3cret"}}}
	_, err = chatOf(t, provider).Dispatch(t.Context(), request)
	var pe *LlmProviderError
	if !errors.As(err, &pe) || pe.Kind != ErrKindConfiguration {
		t.Fatalf("got %v, want configuration", err)
	}
	if text := err.Error(); !strings.Contains(text, "messages") || strings.Contains(text, "s3cret") {
		t.Fatalf("the refusal says %q", text)
	}
}
