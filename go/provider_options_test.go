package llmclient

import (
	"errors"
	"reflect"
	"testing"
)

// A caller's Go values may be of any type that marshals to JSON, and stay as they were.
func TestProviderOptionsTakeAnyGoValue(t *testing.T) {
	type limits struct {
		MaxPrice map[string]int `json:"max_price"`
	}
	preferences := map[string]string{"sort": "price"}
	body := map[string]any{"provider": preferences}
	options := map[string]any{"provider": limits{MaxPrice: map[string]int{"prompt": 1}}, "stop": []string{"END"}}

	merged, err := withProviderOptions(body, options)
	if err != nil {
		t.Fatal(err)
	}
	got, err := marshalJSONNoEscape(merged)
	if err != nil {
		t.Fatal(err)
	}
	if want := `{"provider":{"max_price":{"prompt":1},"sort":"price"},"stop":["END"]}`; string(got) != want {
		t.Errorf("got %s, want %s", got, want)
	}
	if !reflect.DeepEqual(preferences, map[string]string{"sort": "price"}) {
		t.Errorf("the caller's preferences changed: %v", preferences)
	}

	_, err = withProviderOptions(map[string]any{}, map[string]any{"x": func() {}})
	var refused *LlmProviderError
	if !errors.As(err, &refused) || refused.Kind != ErrKindConfiguration {
		t.Errorf("a func: got %v, want a configuration error", err)
	}

	// Text that is not UTF-8 is refused when the request is built for an attempt (spec §6.2.1).
	request := EmbeddingRequest{Model: "m", Inputs: []string{"a"}, ProviderOptions: map[string]any{"x": "\xff"}}
	if err := requireWellFormed(request); !errors.As(err, &refused) || refused.Kind != ErrKindConfiguration {
		t.Errorf("text that is not UTF-8: got %v, want a configuration error", err)
	}
}
