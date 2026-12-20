package llmclient

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
)

const (
	MaxOptionalParameters = 24
	MaxAnyOfParameters    = 16
)

var allowedDialectFormats = map[string]struct{}{
	"date-time": {},
	"time":      {},
	"date":      {},
	"duration":  {},
	"email":     {},
	"hostname":  {},
	"uri":       {},
	"ipv4":      {},
	"ipv6":      {},
	"uuid":      {},
}

var openaiStrictFormats = map[string]struct{}{
	"date-time": {},
	"time":      {},
	"date":      {},
	"duration":  {},
	"email":     {},
	"hostname":  {},
	"ipv4":      {},
	"ipv6":      {},
	"uuid":      {},
}

var disallowedDialectKeywords = []string{
	"oneOf",
	"minimum",
	"maximum",
	"exclusiveMinimum",
	"exclusiveMaximum",
	"multipleOf",
	"minLength",
	"maxLength",
	"pattern",
	"maxItems",
	"uniqueItems",
}

// DialectViolation reports the first depth-first cross-provider JSON Schema dialect violation.
type DialectViolation struct {
	Path   string
	Reason string
}

func (v *DialectViolation) Error() string {
	return fmt.Sprintf("schema violation at %q: %s", v.Path, v.Reason)
}

func escapeJSONPointer(segment string) string {
	s := strings.ReplaceAll(segment, "~", "~0")
	return strings.ReplaceAll(s, "/", "~1")
}

func childPointer(base, segment string) string {
	return base + "/" + escapeJSONPointer(segment)
}

// asPlainJSON returns a value as the adapters send it: json.Marshal, decoded back into
// map[string]any, []any and json.Number. What looks inside a caller's value (both schema checks,
// provider options) judges that form, so every Go spelling of it (typed maps, structs,
// json.RawMessage) gets the same verdict.
func asPlainJSON(value any) (any, error) {
	raw, err := json.Marshal(value)
	if err != nil {
		return nil, err
	}
	return decodeAnyPreserveNumbers(raw)
}

// ValidateDialect checks a JSON Schema against the cross-provider strict dialect (spec §5.2).
// Returns nil if valid or the first depth-first *DialectViolation.
func ValidateDialect(schema any) *DialectViolation {
	schema, err := asPlainJSON(schema)
	if err != nil {
		return &DialectViolation{Path: "", Reason: "schema must marshal to JSON"}
	}
	root, ok := schema.(map[string]any)
	if !ok || root == nil {
		return &DialectViolation{Path: "", Reason: "schema must be a JSON object"}
	}

	defs := make(map[string]any)
	for _, container := range []string{"$defs", "definitions"} {
		if m, ok := root[container].(map[string]any); ok {
			for k, v := range m {
				defs["#/"+container+"/"+escapeJSONPointer(k)] = v
			}
		}
	}

	if v := checkRefCycles(defs); v != nil {
		return v
	}

	optionalCount := 0
	anyOfCount := 0
	if v := walkDialect(schema, "", defs, &optionalCount, &anyOfCount); v != nil {
		return v
	}

	if optionalCount > MaxOptionalParameters {
		return &DialectViolation{
			Path:   "",
			Reason: fmt.Sprintf("optional parameter count %d exceeds limit %d", optionalCount, MaxOptionalParameters),
		}
	}
	if anyOfCount > MaxAnyOfParameters {
		return &DialectViolation{
			Path:   "",
			Reason: fmt.Sprintf("anyOf branch count %d exceeds limit %d", anyOfCount, MaxAnyOfParameters),
		}
	}
	return nil
}

func collectRefs(node any, out *[]string) {
	switch n := node.(type) {
	case map[string]any:
		if r, ok := n["$ref"].(string); ok {
			*out = append(*out, r)
		}
		keys := sortedMapKeys(n)
		for _, k := range keys {
			if k != "$defs" && k != "definitions" {
				collectRefs(n[k], out)
			}
		}
	case []any:
		for _, item := range n {
			collectRefs(item, out)
		}
	}
}

func checkRefCycles(defs map[string]any) *DialectViolation {
	// 0 = unvisited, 1 = visiting, 2 = visited
	color := make(map[string]uint8, len(defs))
	keys := sortedMapKeys(defs)
	type frame struct {
		node     string
		expanded bool
	}
	for _, start := range keys {
		if color[start] != 0 {
			continue
		}
		stack := []frame{{node: start, expanded: false}}
		for len(stack) > 0 {
			top := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			if top.expanded {
				color[top.node] = 2
				continue
			}
			switch color[top.node] {
			case 1:
				return &DialectViolation{
					Path:   strings.TrimPrefix(top.node, "#"),
					Reason: fmt.Sprintf("recursive $ref cycle detected involving %q", top.node),
				}
			case 2:
				continue
			default:
				color[top.node] = 1
				stack = append(stack, frame{node: top.node, expanded: true})
				if val, ok := defs[top.node]; ok {
					var refs []string
					collectRefs(val, &refs)
					for _, target := range refs {
						if color[target] == 1 {
							return &DialectViolation{
								Path:   strings.TrimPrefix(top.node, "#"),
								Reason: fmt.Sprintf("recursive $ref cycle detected at %q", target),
							}
						}
						if _, exists := defs[target]; exists && color[target] == 0 {
							stack = append(stack, frame{node: target, expanded: false})
						}
					}
				}
			}
		}
	}
	return nil
}

func walkDialect(
	node any,
	path string,
	defs map[string]any,
	optionalCount *int,
	anyOfCount *int,
) *DialectViolation {
	obj, ok := node.(map[string]any)
	if !ok || obj == nil {
		return &DialectViolation{Path: path, Reason: "schema node must be an object"}
	}

	for _, kw := range disallowedDialectKeywords {
		if _, exists := obj[kw]; exists {
			return &DialectViolation{
				Path:   path,
				Reason: fmt.Sprintf("keyword %q is not allowed in cross-provider dialect", kw),
			}
		}
	}

	if refVal, exists := obj["$ref"]; exists {
		r, ok := refVal.(string)
		if !ok {
			return &DialectViolation{Path: path, Reason: "$ref must be a string"}
		}
		if !strings.HasPrefix(r, "#/") {
			return &DialectViolation{Path: path, Reason: fmt.Sprintf("external $ref %q is not allowed", r)}
		}
		if _, found := defs[r]; !found {
			return &DialectViolation{Path: path, Reason: fmt.Sprintf("unresolved internal $ref %q", r)}
		}
	}

	if fmtVal, exists := obj["format"]; exists {
		fmtStr, ok := fmtVal.(string)
		if !ok {
			return &DialectViolation{Path: path, Reason: "format must be a string"}
		}
		if _, allowed := allowedDialectFormats[fmtStr]; !allowed {
			return &DialectViolation{Path: path, Reason: fmt.Sprintf("unsupported string format %q", fmtStr)}
		}
	}

	if minItemsVal, exists := obj["minItems"]; exists {
		n, ok := asNonNegInt(minItemsVal)
		if !ok || (n != 0 && n != 1) {
			return &DialectViolation{Path: path, Reason: "minItems must be 0 or 1 in cross-provider dialect"}
		}
	}

	if tyVal, exists := obj["type"]; exists {
		tyStr, ok := tyVal.(string)
		if !ok {
			return &DialectViolation{Path: path, Reason: "type must be a string"}
		}
		switch tyStr {
		case "object", "array", "string", "integer", "number", "boolean", "null":
		default:
			return &DialectViolation{Path: path, Reason: fmt.Sprintf("unsupported JSON Schema type %q", tyStr)}
		}
		if tyStr == "object" {
			addProps, hasAddProps := obj["additionalProperties"]
			b, isBool := addProps.(bool)
			if !hasAddProps || !isBool || b {
				return &DialectViolation{
					Path:   path,
					Reason: "object schema must specify additionalProperties: false",
				}
			}
		}
	}

	// `properties` holds schema nodes whatever the node's `type` (or its absence).
	if props, ok := obj["properties"].(map[string]any); ok {
		required := make(map[string]struct{})
		if reqArr, ok := asStringSlice(obj["required"]); ok {
			for _, s := range reqArr {
				required[s] = struct{}{}
			}
		}
		for _, propName := range sortedMapKeys(props) {
			if _, isReq := required[propName]; !isReq {
				*optionalCount++
			}
			propPath := childPointer(childPointer(path, "properties"), propName)
			if v := walkDialect(props[propName], propPath, defs, optionalCount, anyOfCount); v != nil {
				return v
			}
		}
	}

	if items, exists := obj["items"]; exists {
		if v := walkDialect(items, childPointer(path, "items"), defs, optionalCount, anyOfCount); v != nil {
			return v
		}
	}

	if anyOf, ok := obj["anyOf"].([]any); ok {
		*anyOfCount += len(anyOf)
		for idx, branch := range anyOf {
			bPath := childPointer(childPointer(path, "anyOf"), strconv.Itoa(idx))
			if v := walkDialect(branch, bPath, defs, optionalCount, anyOfCount); v != nil {
				return v
			}
		}
	}

	if path == "" {
		for _, container := range []string{"$defs", "definitions"} {
			if m, ok := obj[container].(map[string]any); ok {
				for _, name := range sortedMapKeys(m) {
					dPath := childPointer(childPointer(path, container), name)
					if v := walkDialect(m[name], dPath, defs, optionalCount, anyOfCount); v != nil {
						return v
					}
				}
			}
		}
	}

	return nil
}

// IsStrictConformant reports whether a function tool schema meets OpenAI's strict subset (spec §5.3).
func IsStrictConformant(schema any) bool {
	schema, err := asPlainJSON(schema)
	if err != nil {
		return false
	}
	root, ok := schema.(map[string]any)
	if !ok || root == nil {
		return false
	}
	if ty, _ := root["type"].(string); ty != "object" {
		return false
	}
	if _, hasAnyOf := root["anyOf"]; hasAnyOf {
		return false
	}
	return checkOpenAIStrictNode(schema)
}

func checkOpenAIStrictNode(node any) bool {
	obj, ok := node.(map[string]any)
	if !ok || obj == nil {
		return false
	}

	ty, _ := obj["type"].(string)
	for key := range obj {
		if !isOpenAIStrictAllowedKey(ty, key) {
			return false
		}
	}

	if fmtVal, exists := obj["format"]; exists {
		s, ok := fmtVal.(string)
		if !ok {
			return false
		}
		if _, ok := openaiStrictFormats[s]; !ok {
			return false
		}
	}

	if ty == "object" {
		addProps, hasAddProps := obj["additionalProperties"]
		b, isBool := addProps.(bool)
		if !hasAddProps || !isBool || b {
			return false
		}
		if props, ok := obj["properties"].(map[string]any); ok && len(props) > 0 {
			reqArr, ok := asStringSlice(obj["required"])
			if !ok {
				return false
			}
			req := make(map[string]struct{}, len(reqArr))
			for _, s := range reqArr {
				req[s] = struct{}{}
			}
			for k, v := range props {
				if _, isReq := req[k]; !isReq || !checkOpenAIStrictNode(v) {
					return false
				}
			}
		}
	}

	if items, exists := obj["items"]; exists {
		if _, isObj := items.(map[string]any); !isObj || !checkOpenAIStrictNode(items) {
			return false
		}
	}

	if anyOf, exists := obj["anyOf"]; exists {
		arr, ok := anyOf.([]any)
		if !ok {
			return false
		}
		for _, branch := range arr {
			if !checkOpenAIStrictNode(branch) {
				return false
			}
		}
	}

	if defsVal, exists := obj["$defs"]; exists {
		m, ok := defsVal.(map[string]any)
		if !ok {
			return false
		}
		for _, v := range m {
			if !checkOpenAIStrictNode(v) {
				return false
			}
		}
	}

	return true
}

func isOpenAIStrictAllowedKey(ty, key string) bool {
	switch key {
	case "type", "description", "enum", "const", "anyOf", "$ref", "$defs":
		return true
	}
	switch ty {
	case "object":
		return key == "properties" || key == "required" || key == "additionalProperties"
	case "array":
		return key == "items" || key == "minItems" || key == "maxItems"
	case "string":
		return key == "pattern" || key == "format"
	case "number", "integer":
		return key == "multipleOf" || key == "maximum" || key == "exclusiveMaximum" || key == "minimum" || key == "exclusiveMinimum"
	default:
		return false
	}
}

// CoerceViaToolUse produces a ToolDefinition and forced ToolChoice for explicit opt-in structured
// output coercion (spec §5.4). Deliberately bypasses ValidateDialect.
func CoerceViaToolUse(name, description string, schema any) (ToolDefinition, ToolChoice) {
	def := ToolDefinition{
		Name:        name,
		Description: description,
		InputSchema: schema,
	}
	return def, ToolChoiceTool{Name: name}
}

// ExtractCoercedResponse returns the JSON object input of the first ToolUseBlock matching expectedName.
func ExtractCoercedResponse(resp *LlmResponse, expectedName string) (map[string]any, error) {
	var firstSeen *string
	for _, block := range resp.Content {
		if tu, ok := block.(ToolUseBlock); ok {
			if tu.Name == expectedName {
				return tu.Input, nil
			}
			if firstSeen == nil {
				n := tu.Name
				firstSeen = &n
			}
		}
	}
	if firstSeen != nil {
		return nil, &CoercionError{
			Kind:     CoercionErrToolNameMismatch,
			Expected: expectedName,
			Found:    *firstSeen,
		}
	}
	return nil, &CoercionError{Kind: CoercionErrNoToolUseBlock}
}

func sortedMapKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	return keys
}

func asStringSlice(v any) ([]string, bool) {
	s, ok := v.([]any)
	if !ok {
		return nil, false
	}
	out := make([]string, 0, len(s))
	for _, item := range s {
		if str, ok := item.(string); ok {
			out = append(out, str)
		}
	}
	return out, true
}

func asNonNegInt(v any) (uint64, bool) {
	switch n := v.(type) {
	case json.Number:
		i, err := n.Int64()
		if err != nil || i < 0 {
			return 0, false
		}
		return uint64(i), true
	case float64:
		if math.IsNaN(n) || math.IsInf(n, 0) || n < 0 || math.Trunc(n) != n {
			return 0, false
		}
		return uint64(n), true
	case int:
		if n < 0 {
			return 0, false
		}
		return uint64(n), true
	case int32:
		if n < 0 {
			return 0, false
		}
		return uint64(n), true
	case int64:
		if n < 0 {
			return 0, false
		}
		return uint64(n), true
	case uint:
		return uint64(n), true
	case uint32:
		return uint64(n), true
	case uint64:
		return n, true
	default:
		return 0, false
	}
}
