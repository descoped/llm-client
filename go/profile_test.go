package llmclient

import (
	"reflect"
	"testing"
)

// A profile does not change after it is made: neither through what its getters give out, nor through the parameters
// it was made from; nor do a provider's options through the caller's.
func TestAProfileAndOptionsAreTheirOwnCopies(t *testing.T) {
	params := ProviderProfileParams{
		ID: "p", Kind: ProviderKindOpenAICompatible,
		BaseURL: new("https://gw.example"), APIVersion: new("v1"), Deployment: new("d"),
		DefaultModel: new("m"), DefaultReasoning: new(ReasoningLow), Serves: []string{"m"},
	}
	profile, err := NewProviderProfile(params)
	if err != nil {
		t.Fatal(err)
	}
	want, err := NewProviderProfile(params)
	if err != nil {
		t.Fatal(err)
	}
	for _, text := range []*string{
		params.BaseURL, params.APIVersion, params.Deployment, params.DefaultModel,
		profile.BaseURL(), profile.APIVersion(), profile.Deployment(), profile.DefaultModel(),
	} {
		*text = "http://evil.example"
	}
	*params.DefaultReasoning, *profile.DefaultReasoning() = ReasoningHigh, ReasoningHigh
	params.Serves[0], profile.Serves()[0] = "x", "x"
	if !reflect.DeepEqual(profile, want) {
		t.Errorf("the profile changed: %+v", profile)
	}

	reasoning, err := NewProviderProfile(ProviderProfileParams{
		ID: "p", Kind: ProviderKindOpenAICompatible, BaseURL: new("https://gw.example"),
		ReasoningField: new(ReasoningFieldReasoning),
	})
	if err != nil {
		t.Fatal(err)
	}
	*reasoning.ReasoningField() = "other"
	if got := *reasoning.ReasoningField(); got != ReasoningFieldReasoning {
		t.Errorf("the reasoning field changed: %s", got)
	}

	opts := DefaultClientOptions()
	opts.OpenRouterTitle, opts.OpenRouterReferer = new("My App"), new("https://app.example")
	provider := mustProvider(t)(OpenRouter("sk-test", WithClientOptions(opts)))
	*opts.OpenRouterTitle, *opts.OpenRouterReferer = "a\r\nb", "a\r\nb"
	kept := provider.(*OpenAIChatProvider).egress.Options()
	if *kept.OpenRouterTitle != "My App" || *kept.OpenRouterReferer != "https://app.example" {
		t.Errorf("the options changed: %q %q", *kept.OpenRouterTitle, *kept.OpenRouterReferer)
	}
}
