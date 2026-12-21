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

	walk := &dialectWalk{defs: defs}
	if v := walk.node(schema, ""); v != nil {
		return v
	}

	if walk.optionalCount > MaxOptionalParameters {
		return &DialectViolation{
			Path:   "",
			Reason: fmt.Sprintf("optional parameter count %d exceeds limit %d", walk.optionalCount, MaxOptionalParameters),
		}
	}
	if walk.anyOfCount > MaxAnyOfParameters {
		return &DialectViolation{
			Path:   "",
			Reason: fmt.Sprintf("anyOf branch count %d exceeds limit %d", walk.anyOfCount, MaxAnyOfParameters),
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

// The colours of the iterative depth-first search for recursive $ref cycles.
const (
	dialectRefUnvisited uint8 = iota
	dialectRefVisiting
	dialectRefVisited
)

type dialectRefFrame struct {
	node     string
	expanded bool
}

// checkRefCycles finds a recursive $ref cycle among the root's definitions with an iterative
// 3-colour depth-first search, taking the definitions in code-point order (spec §5.2).
func checkRefCycles(defs map[string]any) *DialectViolation {
	color := make(map[string]uint8, len(defs))
	for _, start := range sortedMapKeys(defs) {
		if color[start] != dialectRefUnvisited {
			continue
		}
		stack := []dialectRefFrame{{node: start, expanded: false}}
		for len(stack) > 0 {
			top := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			switch {
			case top.expanded:
				color[top.node] = dialectRefVisited
			case color[top.node] == dialectRefVisiting:
				return &DialectViolation{
					Path:   strings.TrimPrefix(top.node, "#"),
					Reason: fmt.Sprintf("recursive $ref cycle detected involving %q", top.node),
				}
			case color[top.node] == dialectRefVisited:
			default:
				color[top.node] = dialectRefVisiting
				stack = append(stack, dialectRefFrame{node: top.node, expanded: true})
				targets, v := enterRefDefinition(defs, color, top.node)
				if v != nil {
					return v
				}
				stack = append(stack, targets...)
			}
		}
	}
	return nil
}

// enterRefDefinition reads the $ref targets of the definition node, which the search has just
// marked visiting: a target still being visited is a cycle, and each unvisited definition among
// them is returned, in the order they appear, to be visited next.
func enterRefDefinition(defs map[string]any, color map[string]uint8, node string) ([]dialectRefFrame, *DialectViolation) {
	val, ok := defs[node]
	if !ok {
		return nil, nil
	}
	var refs []string
	collectRefs(val, &refs)
	var targets []dialectRefFrame
	for _, target := range refs {
		if color[target] == dialectRefVisiting {
			return nil, &DialectViolation{
				Path:   strings.TrimPrefix(node, "#"),
				Reason: fmt.Sprintf("recursive $ref cycle detected at %q", target),
			}
		}
		if _, exists := defs[target]; exists && color[target] == dialectRefUnvisited {
			targets = append(targets, dialectRefFrame{node: target, expanded: false})
		}
	}
	return targets, nil
}

// dialectWalk is the depth-first traversal of validate_dialect: the root's definitions that an
// internal $ref resolves into, and the totals of optional properties and anyOf branches that the
// limits are checked against after it (spec §5.2).
type dialectWalk struct {
	defs          map[string]any
	optionalCount int
	anyOfCount    int
}

// node checks a schema node's own keywords, then walks its properties in code-point order of their
// names, then items, then the anyOf branches in array order, and at the root the $defs and
// definitions entries in code-point order of their names.
func (w *dialectWalk) node(node any, path string) *DialectViolation {
	obj, ok := node.(map[string]any)
	if !ok || obj == nil {
		return &DialectViolation{Path: path, Reason: "schema node must be an object"}
	}
	if v := w.checkOwnKeywords(obj, path); v != nil {
		return v
	}
	if v := w.properties(obj, path); v != nil {
		return v
	}
	if items, exists := obj["items"]; exists {
		if v := w.node(items, childPointer(path, "items")); v != nil {
			return v
		}
	}
	if v := w.anyOf(obj, path); v != nil {
		return v
	}
	if path == "" {
		return w.rootDefinitions(obj)
	}
	return nil
}

// checkOwnKeywords checks the keywords of one node, without its subschemas.
func (w *dialectWalk) checkOwnKeywords(obj map[string]any, path string) *DialectViolation {
	if v := checkDialectDisallowedKeywords(obj, path); v != nil {
		return v
	}
	if v := w.checkRef(obj, path); v != nil {
		return v
	}
	if v := checkDialectFormat(obj, path); v != nil {
		return v
	}
	if v := checkDialectMinItems(obj, path); v != nil {
		return v
	}
	return checkDialectType(obj, path)
}

func checkDialectDisallowedKeywords(obj map[string]any, path string) *DialectViolation {
	for _, kw := range disallowedDialectKeywords {
		if _, exists := obj[kw]; exists {
			return &DialectViolation{
				Path:   path,
				Reason: fmt.Sprintf("keyword %q is not allowed in cross-provider dialect", kw),
			}
		}
	}
	return nil
}

// checkRef allows only an internal $ref that resolves into the root's $defs or definitions.
func (w *dialectWalk) checkRef(obj map[string]any, path string) *DialectViolation {
	refVal, exists := obj["$ref"]
	if !exists {
		return nil
	}
	r, ok := refVal.(string)
	if !ok {
		return &DialectViolation{Path: path, Reason: "$ref must be a string"}
	}
	if !strings.HasPrefix(r, "#/") {
		return &DialectViolation{Path: path, Reason: fmt.Sprintf("external $ref %q is not allowed", r)}
	}
	if _, found := w.defs[r]; !found {
		return &DialectViolation{Path: path, Reason: fmt.Sprintf("unresolved internal $ref %q", r)}
	}
	return nil
}

func checkDialectFormat(obj map[string]any, path string) *DialectViolation {
	fmtVal, exists := obj["format"]
	if !exists {
		return nil
	}
	fmtStr, ok := fmtVal.(string)
	if !ok {
		return &DialectViolation{Path: path, Reason: "format must be a string"}
	}
	if _, allowed := allowedDialectFormats[fmtStr]; !allowed {
		return &DialectViolation{Path: path, Reason: fmt.Sprintf("unsupported string format %q", fmtStr)}
	}
	return nil
}

func checkDialectMinItems(obj map[string]any, path string) *DialectViolation {
	minItemsVal, exists := obj["minItems"]
	if !exists {
		return nil
	}
	if n, ok := asNonNegInt(minItemsVal); !ok || (n != 0 && n != 1) {
		return &DialectViolation{Path: path, Reason: "minItems must be 0 or 1 in cross-provider dialect"}
	}
	return nil
}

// checkDialectType allows the seven JSON Schema types, and requires additionalProperties: false on
// an object.
func checkDialectType(obj map[string]any, path string) *DialectViolation {
	tyVal, exists := obj["type"]
	if !exists {
		return nil
	}
	tyStr, ok := tyVal.(string)
	if !ok {
		return &DialectViolation{Path: path, Reason: "type must be a string"}
	}
	switch tyStr {
	case "object", "array", "string", "integer", "number", "boolean", "null":
	default:
		return &DialectViolation{Path: path, Reason: fmt.Sprintf("unsupported JSON Schema type %q", tyStr)}
	}
	if tyStr != "object" {
		return nil
	}
	if b, isBool := obj["additionalProperties"].(bool); !isBool || b {
		return &DialectViolation{
			Path:   path,
			Reason: "object schema must specify additionalProperties: false",
		}
	}
	return nil
}

// properties walks the node's properties in code-point order of their names, counting each one that
// required does not list as optional. They are schema nodes whatever the node's type (or its absence).
func (w *dialectWalk) properties(obj map[string]any, path string) *DialectViolation {
	props, ok := obj["properties"].(map[string]any)
	if !ok {
		return nil
	}
	required, _ := asStringSlice(obj["required"])
	for _, propName := range sortedMapKeys(props) {
		if !slices.Contains(required, propName) {
			w.optionalCount++
		}
		if v := w.node(props[propName], childPointer(childPointer(path, "properties"), propName)); v != nil {
			return v
		}
	}
	return nil
}

// anyOf counts the node's anyOf branches and walks them in array order.
func (w *dialectWalk) anyOf(obj map[string]any, path string) *DialectViolation {
	anyOf, ok := obj["anyOf"].([]any)
	if !ok {
		return nil
	}
	w.anyOfCount += len(anyOf)
	for idx, branch := range anyOf {
		if v := w.node(branch, childPointer(childPointer(path, "anyOf"), strconv.Itoa(idx))); v != nil {
			return v
		}
	}
	return nil
}

// rootDefinitions walks the root's $defs, then its definitions, each in code-point order of the names.
func (w *dialectWalk) rootDefinitions(root map[string]any) *DialectViolation {
	for _, container := range []string{"$defs", "definitions"} {
		m, ok := root[container].(map[string]any)
		if !ok {
			continue
		}
		for _, name := range sortedMapKeys(m) {
			if v := w.node(m[name], childPointer(childPointer("", container), name)); v != nil {
				return v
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

// checkOpenAIStrictNode reports whether one schema node and its subschemas meet OpenAI's strict
// subset (spec §5.3).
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
	return openAIStrictFormatAllowed(obj) &&
		(ty != "object" || openAIStrictObjectConformant(obj)) &&
		openAIStrictItemsConformant(obj) &&
		openAIStrictAnyOfConformant(obj) &&
		openAIStrictDefsConformant(obj)
}

// openAIStrictFormatAllowed: a format, when present, is one of OpenAI's strict string formats.
func openAIStrictFormatAllowed(obj map[string]any) bool {
	fmtVal, exists := obj["format"]
	if !exists {
		return true
	}
	s, ok := fmtVal.(string)
	if !ok {
		return false
	}
	_, allowed := openaiStrictFormats[s]
	return allowed
}

// openAIStrictObjectConformant: an object sets additionalProperties: false and lists every key of a
// non-empty properties in required, and each property is conformant.
func openAIStrictObjectConformant(obj map[string]any) bool {
	if b, isBool := obj["additionalProperties"].(bool); !isBool || b {
		return false
	}
	props, ok := obj["properties"].(map[string]any)
	if !ok || len(props) == 0 {
		return true
	}
	required, ok := asStringSlice(obj["required"])
	if !ok {
		return false
	}
	for k, v := range props {
		if !slices.Contains(required, k) || !checkOpenAIStrictNode(v) {
			return false
		}
	}
	return true
}

// openAIStrictItemsConformant: items, when present, is a single conformant schema.
func openAIStrictItemsConformant(obj map[string]any) bool {
	items, exists := obj["items"]
	if !exists {
		return true
	}
	_, isObj := items.(map[string]any)
	return isObj && checkOpenAIStrictNode(items)
}

// openAIStrictAnyOfConformant: anyOf, when present, is an array of conformant branches.
func openAIStrictAnyOfConformant(obj map[string]any) bool {
	anyOf, exists := obj["anyOf"]
	if !exists {
		return true
	}
	arr, ok := anyOf.([]any)
	if !ok {
		return false
	}
	for _, branch := range arr {
		if !checkOpenAIStrictNode(branch) {
			return false
		}
	}
	return true
}

// openAIStrictDefsConformant: $defs, when present, is an object of conformant definitions.
func openAIStrictDefsConformant(obj map[string]any) bool {
	defsVal, exists := obj["$defs"]
	if !exists {
		return true
	}
	m, ok := defsVal.(map[string]any)
	if !ok {
		return false
	}
	for _, v := range m {
		if !checkOpenAIStrictNode(v) {
			return false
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
