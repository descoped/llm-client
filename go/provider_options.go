package llmclient

import (
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"
)

// This file adds a request's ProviderOptions to the body the adapter built (spec §7, "Provider options"): an
// option adds a field and never replaces one.

// withProviderOptions returns the JSON body with the options in it.
func withProviderOptions(body, options map[string]any) (map[string]any, error) {
	checked, err := checkedProviderOptions(options)
	if err != nil {
		return nil, err
	}
	return mergeProviderOptions(body, checked, "")
}

// formField is one text part of a multipart/form-data body.
type formField struct{ name, value string }

// providerOptionParts returns the options as the text parts of a multipart/form-data body, in order; taken are
// the names of the parts the body already has.
func providerOptionParts(options map[string]any, taken []string) ([]formField, error) {
	checked, err := checkedProviderOptions(options)
	if err != nil {
		return nil, err
	}
	var parts []formField
	for _, name := range slices.Sorted(maps.Keys(checked)) {
		if name == "" || strings.ContainsAny(name, "\"\r\n") {
			return nil, NewConfigurationError(fmt.Sprintf(
				"request.provider_options has the key %q, which cannot name a part of a form", name))
		}
		if slices.Contains(taken, name) {
			return nil, takenByLibrary(name)
		}
		values, isList := checked[name].([]any)
		if !isList {
			values = []any{checked[name]}
		}
		for _, value := range values {
			text, isText := value.(string)
			if !isText {
				encoded, err := jsonInString(value)
				if err != nil {
					return nil, NewInternalError(fmt.Sprintf("marshal request.provider_options: %v", err))
				}
				text = string(encoded)
			}
			parts = append(parts, formField{name, text})
		}
	}
	return parts, nil
}

// checkedProviderOptions returns the options in the form asPlainJSON gives every value.
func checkedProviderOptions(options map[string]any) (map[string]any, error) {
	if len(options) == 0 {
		return nil, nil
	}
	plain, err := asPlainJSON(options)
	if err != nil {
		return nil, NewConfigurationError("request.provider_options must hold only JSON values")
	}
	checked, _ := plain.(map[string]any)
	// The call decides how the answer is read.
	if _, found := checked["stream"]; found {
		return nil, NewConfigurationError(
			"request.provider_options must not hold stream: the call decides whether it streams")
	}
	return checked, nil
}

func mergeProviderOptions(body, options map[string]any, path string) (map[string]any, error) {
	merged := maps.Clone(body)
	for _, key := range slices.Sorted(maps.Keys(options)) {
		found, has := body[key]
		if !has {
			merged[key] = options[key]
			continue
		}
		more, isObject := options[key].(map[string]any)
		if !isObject {
			return nil, takenByLibrary(path + key)
		}
		// An object of the adapter is used as it is: read again, a schema in it would lose the order of its keys.
		inner, isObject := found.(map[string]any)
		if !isObject {
			// The caller's OpenRouter preferences may be of any Go type.
			plain, err := asPlainJSON(found)
			if err != nil {
				return nil, encodeError(path+key, err)
			}
			if inner, isObject = plain.(map[string]any); !isObject {
				return nil, takenByLibrary(path + key)
			}
		}
		var err error
		if merged[key], err = mergeProviderOptions(inner, more, path+key+"."); err != nil {
			return nil, err
		}
	}
	return merged, nil
}

func takenByLibrary(key string) error {
	return NewConfigurationError(fmt.Sprintf(
		"request.provider_options holds %s, which the request already sets", key))
}

// decodeProviderOptions reads provider_options of a request's JSON form; numbers keep their digits.
func decodeProviderOptions(raw map[string]json.RawMessage) (map[string]any, error) {
	value, ok := raw["provider_options"]
	if !ok || isJSONNull(value) {
		return nil, nil
	}
	decoded, err := decodeAnyPreserveNumbers(value)
	if err != nil {
		return nil, err
	}
	options, ok := decoded.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("field \"provider_options\" must be an object")
	}
	return options, nil
}
