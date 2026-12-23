package llmclient

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

// The parts that the readers and the writers of the JSON forms share (spec §1.5).

// decodeRequired decodes the field key, which must be there and must not be null.
func decodeRequired[T any](raw map[string]json.RawMessage, key string) (T, error) {
	val, err := decodeOptional[T](raw, key)
	if err != nil {
		return *new(T), err
	}
	if val == nil {
		return *new(T), fmt.Errorf("missing required field %q", key)
	}
	return *val, nil
}

// decodeInteger decodes an integer other than a count a caller sets, which must be there and must not be null.
func decodeInteger(raw map[string]json.RawMessage, key string) (uint64, error) {
	val, err := decodeOptionalInteger(raw, key)
	if err != nil {
		return 0, err
	}
	if val == nil {
		return 0, fmt.Errorf("missing required field %q", key)
	}
	return *val, nil
}

// decodeListOrEmpty decodes a list of objects, empty when it is absent or null.
func decodeListOrEmpty[T any](raw map[string]json.RawMessage, key string) ([]T, error) {
	items, err := decodeOptional[[]T](raw, key)
	if err != nil {
		return nil, err
	}
	if items == nil {
		return []T{}, nil
	}
	return *items, nil
}

// decodeStringsOrEmpty decodes a list of strings, empty when it is absent or null.
func decodeStringsOrEmpty(raw map[string]json.RawMessage, key string) ([]string, error) {
	items, err := decodeOptionalStrings(raw, key)
	if err != nil {
		return nil, err
	}
	return listOrEmpty(items), nil
}

// decodeStringsOrNil decodes a list of strings that is left out when it is empty: nil when it is absent, null or
// empty.
func decodeStringsOrNil(raw map[string]json.RawMessage, key string) ([]string, error) {
	items, err := decodeOptionalStrings(raw, key)
	if err != nil || len(items) == 0 {
		return nil, err
	}
	return items, nil
}

// decodeOptionalNumbers decodes a list of numbers, nil when it is absent or null.
func decodeOptionalNumbers(raw map[string]json.RawMessage, key string) ([]float64, error) {
	items, err := decodeOptional[[]*float64](raw, key)
	if err != nil || items == nil {
		return nil, err
	}
	numbers := make([]float64, 0, len(*items))
	for _, item := range *items {
		if item == nil {
			return nil, fmt.Errorf("field %q: expected a number, got null", key)
		}
		numbers = append(numbers, *item)
	}
	return numbers, nil
}

// decodeOptionalObject decodes a JSON object as received, its numbers with their digits: nil when it is absent, null
// or empty.
func decodeOptionalObject(raw map[string]json.RawMessage, key string) (map[string]any, error) {
	val, ok := raw[key]
	if !ok || isJSONNull(val) {
		return nil, nil
	}
	decoded, err := decodeAnyPreserveNumbers(val)
	if err != nil {
		return nil, fmt.Errorf("field %q: %w", key, err)
	}
	object, ok := decoded.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("field %q must be an object", key)
	}
	if len(object) == 0 {
		return nil, nil
	}
	return object, nil
}

// decodeBytes decodes the bytes of the field key, which must be there: base64 as an encoder writes it, with its
// padding and nothing else.
func decodeBytes(raw map[string]json.RawMessage, key string) ([]byte, error) {
	text, err := decodeRequired[string](raw, key)
	if err != nil {
		return nil, err
	}
	data, err := base64.StdEncoding.Strict().DecodeString(text)
	// The decoder skips line breaks, which a base64 string has none of.
	if err != nil || strings.ContainsAny(text, "\r\n") {
		return nil, fmt.Errorf("field %q must be base64", key)
	}
	return data, nil
}

var errUsageWithoutCount = errors.New("a usage must have at least one count")

// decodeInputAndOutputTokens decodes a usage of input_tokens and output_tokens, at least one of them.
func decodeInputAndOutputTokens(data []byte) (in, out *uint64, err error) {
	raw, err := decodeStrictObject(data, allowedKeys("input_tokens", "output_tokens"))
	if err != nil {
		return nil, nil, err
	}
	if in, err = decodeOptionalInteger(raw, "input_tokens"); err != nil {
		return nil, nil, err
	}
	if out, err = decodeOptionalInteger(raw, "output_tokens"); err != nil {
		return nil, nil, err
	}
	if in == nil && out == nil {
		return nil, nil, errUsageWithoutCount
	}
	return in, out, nil
}

// float32s is a list of binary32 numbers. encoding/json would read a null in it as 0.
type float32s []float32

func (v *float32s) UnmarshalJSON(data []byte) error {
	if bytes.Contains(data, []byte("null")) {
		return errors.New("expected a list of numbers, got null")
	}
	var numbers []float32
	if err := json.Unmarshal(data, &numbers); err != nil {
		return err
	}
	*v = numbers
	return nil
}

// listOrEmpty is list, or an empty list for nil, which encoding/json writes as null.
func listOrEmpty[T any](list []T) []T {
	if list == nil {
		return []T{}
	}
	return list
}
