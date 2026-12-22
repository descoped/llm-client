package llmclient

import (
	"encoding/json"
	"fmt"
	"math"
	"regexp"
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

// collectRefs adds the $refs of a schema node, its own first and then those below it in code-point order of its
// keys. A property may have the name of a definition container, so names are not keywords.
func collectRefs(node any, out *[]string) {
	switch n := node.(type) {
	case map[string]any:
		if r, ok := n["$ref"].(string); ok {
			*out = append(*out, r)
		}
		for _, k := range sortedMapKeys(n) {
			if props, ok := n[k].(map[string]any); ok && k == "properties" {
				for _, name := range sortedMapKeys(props) {
					collectRefs(props[name], out)
				}
			} else if k != "$defs" && k != "definitions" {
				collectRefs(n[k], out)
			}
		}
	case []any:
		for _, item := range n {
			collectRefs(item, out)
		}
	}
}

// refVisit is a definition on the path of the search for recursive $ref cycles, with its $refs not yet followed.
type refVisit struct {
	node string
	refs []string
}

// checkRefCycles finds a recursive $ref cycle among the root's definitions with an iterative depth-first search,
// taking the definitions in code-point order (spec §5.2).
func checkRefCycles(defs map[string]any) *DialectViolation {
	open, closed := map[string]bool{}, map[string]bool{}
	enter := func(node string) refVisit {
		open[node] = true
		visit := refVisit{node: node}
		collectRefs(defs[node], &visit.refs)
		return visit
	}
	for _, start := range sortedMapKeys(defs) {
		if closed[start] {
			continue
		}
		path := []refVisit{enter(start)}
		for len(path) > 0 {
			top := &path[len(path)-1]
			if len(top.refs) == 0 {
				delete(open, top.node)
				closed[top.node] = true
				path = path[:len(path)-1]
				continue
			}
			target := top.refs[0]
			top.refs = top.refs[1:]
			if open[target] {
				return &DialectViolation{
					Path:   strings.TrimPrefix(top.node, "#"),
					Reason: fmt.Sprintf("recursive $ref cycle detected at %q", target),
				}
			}
			if _, exists := defs[target]; exists && !closed[target] {
				path = append(path, enter(target))
			}
		}
	}
	return nil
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
	if !isSchemaType(tyStr) {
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
	definitions, _ := root["$defs"].(map[string]any)
	return strictSchema{definitions}.node(root, 0)
}

// maxStrictObjectLevels is the deepest OpenAI's strict mode takes objects nested in each other, as the schema is
// written.
const maxStrictObjectLevels = 10

var lookaround = regexp.MustCompile(`\(\?<?[=!]`)

func isSchemaType(name string) bool {
	switch name {
	case "object", "array", "string", "integer", "number", "boolean", "null":
		return true
	default:
		return false
	}
}

// strictTypes returns the types a node names, none when it has no type; false for a type OpenAI refuses.
func strictTypes(node map[string]any) ([]string, bool) {
	named, exists := node["type"]
	if !exists {
		return nil, true
	}
	names, isList := named.([]any)
	if !isList {
		names = []any{named}
	}
	types := make([]string, 0, len(names))
	for _, name := range names {
		ty, _ := name.(string)
		if !isSchemaType(ty) || slices.Contains(types, ty) {
			return nil, false
		}
		types = append(types, ty)
	}
	return types, len(types) > 0
}

// strictSchema judges the nodes of one schema by OpenAI's strict subset (spec §5.3); definitions are its root's $defs.
type strictSchema struct{ definitions map[string]any }

// node reports whether a node and all below it are in the subset; level counts the objects around it.
func (s strictSchema) node(node any, level int) bool {
	obj, ok := node.(map[string]any)
	if !ok || obj == nil {
		return false
	}
	if target, isRef := obj["$ref"]; isRef {
		return len(obj) == 1 && s.ref(target)
	}
	types, ok := strictTypes(obj)
	if !ok {
		return false
	}
	_, hasEnum := obj["enum"]
	_, hasAnyOf := obj["anyOf"]
	if len(types) == 0 && !hasEnum && !hasAnyOf {
		return false
	}
	if _, hasItems := obj["items"]; !hasItems && slices.Contains(types, "array") {
		return false
	}
	if slices.Contains(types, "object") {
		level++
		if level > maxStrictObjectLevels || !isStrictObject(obj) {
			return false
		}
	}
	for key, value := range obj {
		if !isStrictKeyword(types, key) || !s.value(key, value, level) {
			return false
		}
	}
	return true
}

// value reports whether the strict mode takes the value of a keyword; level counts the objects around it.
func (s strictSchema) value(key string, value any, level int) bool {
	switch key {
	case "enum":
		values, ok := value.([]any)
		return ok && len(values) > 0 && !slices.ContainsFunc(values, isObjectOrArray)
	case "format":
		name, _ := value.(string)
		_, allowed := openaiStrictFormats[name]
		return allowed
	case "pattern":
		pattern, ok := value.(string)
		return ok && !lookaround.MatchString(pattern)
	case "items":
		return s.node(value, level)
	case "anyOf":
		branches, ok := value.([]any)
		return ok && len(branches) > 0 && !slices.ContainsFunc(branches, func(b any) bool { return !s.node(b, level) })
	case "properties":
		return s.nodes(value, level)
	case "$defs":
		return s.nodes(value, 0)
	default:
		return true
	}
}

// nodes reports whether value is an object whose values are all in the subset.
func (s strictSchema) nodes(value any, level int) bool {
	byName, ok := value.(map[string]any)
	if !ok {
		return false
	}
	for _, node := range byName {
		if !s.node(node, level) {
			return false
		}
	}
	return true
}

// ref reports whether a $ref is the root or a definition of the root, by its name as written.
func (s strictSchema) ref(target any) bool {
	text, _ := target.(string)
	if text == "#" {
		return true
	}
	name, ok := strings.CutPrefix(text, "#/$defs/")
	_, defined := s.definitions[name]
	return ok && defined && !strings.ContainsAny(name, "/~")
}

func isObjectOrArray(value any) bool {
	switch value.(type) {
	case map[string]any, []any:
		return true
	default:
		return false
	}
}

// isStrictObject reports whether an object is closed and requires exactly the properties it has.
func isStrictObject(obj map[string]any) bool {
	props, ok := obj["properties"].(map[string]any)
	if closed, isBool := obj["additionalProperties"].(bool); !ok || !isBool || closed {
		return false
	}
	value, exists := obj["required"]
	if !exists {
		return len(props) == 0
	}
	required, ok := value.([]any)
	if !ok || len(required) != len(props) {
		return false
	}
	for name := range props {
		if !slices.Contains(required, any(name)) {
			return false
		}
	}
	return true
}

// isStrictKeyword reports whether OpenAI allows a keyword in a strict node that has one of types.
func isStrictKeyword(types []string, key string) bool {
	switch key {
	case "type", "description", "enum", "const", "anyOf", "$ref", "$defs":
		return true
	}
	return slices.ContainsFunc(types, func(ty string) bool { return isStrictTypeKeyword(ty, key) })
}

func isStrictTypeKeyword(ty, key string) bool {
	switch ty {
	case "object":
		return key == "properties" || key == "required" || key == "additionalProperties"
	case "array":
		return key == "items" || key == "minItems" || key == "maxItems"
	case "string":
		return key == "minLength" || key == "maxLength" || key == "pattern" || key == "format"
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
