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

// allowedFormats are the string formats OpenAI, Anthropic and Gemini all take.
var allowedFormats = []string{
	"date-time", "time", "date", "duration", "email", "hostname", "ipv4", "ipv6", "uuid",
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

// ValidateDialect checks a schema meant for several providers against the JSON Schema subset that OpenAI,
// Anthropic and Gemini all take (spec §5.2). No call runs it.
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
	return walk.node(schema, "")
}

// collectRefs adds the $refs of a schema node, its own first and then those below it in code-point order of its
// keys.
func collectRefs(node any, out *[]string) {
	switch n := node.(type) {
	case map[string]any:
		if r, ok := n["$ref"].(string); ok {
			*out = append(*out, r)
		}
		for _, value := range valuesBelow(n) {
			collectRefs(value, out)
		}
	case []any:
		for _, item := range n {
			collectRefs(item, out)
		}
	}
}

// valuesBelow is the values of a schema node's keywords without its definitions, with each of its properties by itself,
// in code-point order of the keys. A property may have the name of a definition container, so names are not keywords.
func valuesBelow(node map[string]any) []any {
	var values []any
	for _, key := range sortedMapKeys(node) {
		if props, ok := node[key].(map[string]any); ok && key == "properties" {
			for _, name := range sortedMapKeys(props) {
				values = append(values, props[name])
			}
		} else if key != "$defs" && key != "definitions" {
			values = append(values, node[key])
		}
	}
	return values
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
// internal $ref resolves into (spec §5.2).
type dialectWalk struct {
	defs map[string]any
}

// node checks a schema node's own keywords, then walks its properties in code-point order of their
// names, its items, or its anyOf branches in array order, and at the root the $defs and definitions
// entries in code-point order of their names.
func (w *dialectWalk) node(node any, path string) *DialectViolation {
	obj, ok := node.(map[string]any)
	if !ok || obj == nil {
		return &DialectViolation{Path: path, Reason: "schema node must be an object"}
	}
	if reason := w.nodeViolation(obj, path == ""); reason != "" {
		return &DialectViolation{Path: path, Reason: reason}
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

// nodeViolation says what the dialect refuses in a node's own keywords, without the schemas below it; "" when nothing.
func (w *dialectWalk) nodeViolation(obj map[string]any, isRoot bool) string {
	keys := sortedMapKeys(obj)
	if isRoot {
		if reason := rootViolation(obj); reason != "" {
			return reason
		}
		keys = slices.DeleteFunc(keys, isDialectRootKeyword)
	}
	if reason := annotationViolation(obj); reason != "" {
		return reason
	}
	if target, isRef := obj["$ref"]; isRef {
		if key, found := firstOutside(keys, func(key string) bool { return key == "$ref" }); found {
			return fmt.Sprintf("keyword %q is not allowed beside $ref", key)
		}
		return w.refViolation(target)
	}
	if value, isAnyOf := obj["anyOf"]; isAnyOf {
		return anyOfViolation(value, keys)
	}
	types, ok := nodeTypes(obj)
	if !ok {
		return "type must be a JSON Schema type or a list of them without a repeat"
	}
	if key, found := firstOutside(keys, func(key string) bool { return isDialectKeyword(types, key) }); found {
		return fmt.Sprintf("keyword %q is not allowed here in cross-provider dialect", key)
	}
	if _, hasEnum := obj["enum"]; len(types) == 0 && !hasEnum {
		return "a schema node must have a type, an enum, an anyOf or a $ref"
	}
	if reason := valuesViolation(obj, types); reason != "" {
		return reason
	}
	return typedViolation(obj, types)
}

// firstOutside is the first of a node's keywords that allowed does not take.
func firstOutside(keys []string, allowed func(key string) bool) (string, bool) {
	for _, key := range keys {
		if !allowed(key) {
			return key, true
		}
	}
	return "", false
}

// anyOfViolation checks an anyOf and keys, the keywords of its node.
func anyOfViolation(value any, keys []string) string {
	if key, found := firstOutside(keys, func(key string) bool { return key == "anyOf" || isAnnotation(key) }); found {
		return fmt.Sprintf("keyword %q is not allowed beside anyOf", key)
	}
	if branches, ok := value.([]any); !ok || len(branches) == 0 {
		return "anyOf must be a non-empty list of schemas"
	}
	return ""
}

// rootViolation checks the root's type and the values of the keywords that only the root has.
func rootViolation(root map[string]any) string {
	if ty, _ := root["type"].(string); ty != "object" {
		return "the root must be an object schema with type \"object\""
	}
	for _, key := range []string{"$defs", "definitions"} {
		if value, exists := root[key]; exists {
			if _, ok := value.(map[string]any); !ok {
				return key + " must be a JSON object of schemas"
			}
		}
	}
	return firstNotString(root, "$schema", "$id")
}

// annotationViolation checks the values of the annotations; a default is any value.
func annotationViolation(obj map[string]any) string {
	if examples, exists := obj["examples"]; exists {
		if _, ok := examples.([]any); !ok {
			return "examples must be a list"
		}
	}
	return firstNotString(obj, "title", "description")
}

// firstNotString says which of the keys has a value that is not a string; "" when none.
func firstNotString(obj map[string]any, keys ...string) string {
	for _, key := range keys {
		if value, exists := obj[key]; exists {
			if _, ok := value.(string); !ok {
				return key + " must be a string"
			}
		}
	}
	return ""
}

func isAnnotation(key string) bool {
	return key == "title" || key == "description" || key == "default" || key == "examples"
}

// isDialectRootKeyword reports whether only the root of a dialect schema may have the keyword.
func isDialectRootKeyword(key string) bool {
	return key == "$defs" || key == "definitions" || key == "$schema" || key == "$id"
}

// isDialectKeyword reports whether a dialect node that has one of types may have the keyword.
func isDialectKeyword(types []string, key string) bool {
	if isAnnotation(key) || key == "type" || key == "enum" || key == "const" {
		return true
	}
	return slices.ContainsFunc(types, func(ty string) bool {
		switch ty {
		case "object":
			return key == "properties" || key == "required" || key == "additionalProperties"
		case "array":
			return key == "items" || key == "minItems"
		case "string":
			return key == "minLength" || key == "maxLength" || key == "pattern" || key == "format"
		default:
			return false
		}
	})
}

// refViolation allows only a $ref that names a definition of the root, by a name every vendor finds.
func (w *dialectWalk) refViolation(value any) string {
	target, ok := value.(string)
	if !ok {
		return "$ref must be a string"
	}
	name, found := strings.CutPrefix(target, "#/$defs/")
	if !found {
		name, found = strings.CutPrefix(target, "#/definitions/")
	}
	if !found {
		return fmt.Sprintf("$ref %q must name a definition of the root, as #/$defs/<name>", target)
	}
	if !definitionName.MatchString(name) {
		return fmt.Sprintf("the name in $ref %q must have only ASCII letters, digits, '.', '_' and '-'", target)
	}
	if _, defined := w.defs[target]; !defined {
		return fmt.Sprintf("unresolved internal $ref %q", target)
	}
	return ""
}

// valuesViolation checks the values of enum and const, and the one type they have beside them.
func valuesViolation(obj map[string]any, types []string) string {
	enum, hasEnum := obj["enum"]
	constant, hasConst := obj["const"]
	if !hasEnum && !hasConst {
		return ""
	}
	if _, isList := obj["type"].([]any); isList {
		return "enum and const take one type beside them, not a list; use anyOf for a value that may be null"
	}
	if hasEnum && !isPlainEnum(enum, types) {
		return "enum must be a non-empty list of strings, numbers, booleans and null, each of the node's type"
	}
	if hasConst && (len(types) == 0 || !isPlainValue(constant, types)) {
		return "const must be a string, number, boolean or null of the type beside it"
	}
	return ""
}

// typedViolation checks what an object, an array and a string must have, and the values of their keywords.
func typedViolation(obj map[string]any, types []string) string {
	isObject, isArray := slices.Contains(types, "object"), slices.Contains(types, "array")
	if isObject && isArray {
		return "a type list must not hold both object and array"
	}
	if isObject && !isStrictObject(obj) {
		return "object schema must have additionalProperties: false, properties, and each of them once in required"
	}
	if _, hasItems := obj["items"]; isArray && !hasItems {
		return "array schema must have items"
	}
	if reason := sizeViolation(obj); reason != "" {
		return reason
	}
	if format, exists := obj["format"]; exists && !isAllowedFormat(format) {
		return fmt.Sprintf("unsupported string format %q", fmt.Sprint(format))
	}
	if pattern, exists := obj["pattern"]; exists && !isDialectPattern(pattern) {
		return "pattern must be a string without a word boundary, a backreference, a Unicode property and any (? but (?:"
	}
	return ""
}

// sizeViolation checks the values of the keywords that bound the size of an array or a string.
func sizeViolation(obj map[string]any) string {
	if minItems, exists := obj["minItems"]; exists {
		if n, ok := asNonNegInt(minItems); !ok || n > 1 {
			return "minItems must be 0 or 1 in cross-provider dialect"
		}
	}
	for _, key := range []string{"minLength", "maxLength"} {
		if length, exists := obj[key]; exists {
			if _, ok := asNonNegInt(length); !ok {
				return key + " must be a whole number of 0 or more"
			}
		}
	}
	return ""
}

// properties walks the node's properties in code-point order of their names.
func (w *dialectWalk) properties(obj map[string]any, path string) *DialectViolation {
	props, ok := obj["properties"].(map[string]any)
	if !ok {
		return nil
	}
	for _, propName := range sortedMapKeys(props) {
		if v := w.node(props[propName], childPointer(childPointer(path, "properties"), propName)); v != nil {
			return v
		}
	}
	return nil
}

// anyOf walks the node's anyOf branches in array order.
func (w *dialectWalk) anyOf(obj map[string]any, path string) *DialectViolation {
	anyOf, ok := obj["anyOf"].([]any)
	if !ok {
		return nil
	}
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

var (
	// definitionName is a definition name that OpenAI and Anthropic find as a $ref writes it.
	definitionName = regexp.MustCompile(`^[A-Za-z0-9._-]+$`)
	// patternEscape is an escape in a pattern, and characterClass a class in one without its escapes.
	patternEscape  = regexp.MustCompile(`(?s)\\.`)
	characterClass = regexp.MustCompile(`\[[^\]]*\]?`)
	lookaround     = regexp.MustCompile(`\(\?<?[=!]`)
	specialGroup   = regexp.MustCompile(`\(\?([^:]|$)`)
)

func isSchemaType(name string) bool {
	switch name {
	case "object", "array", "string", "integer", "number", "boolean", "null":
		return true
	default:
		return false
	}
}

func isAllowedFormat(value any) bool {
	name, ok := value.(string)
	return ok && slices.Contains(allowedFormats, name)
}

// patternGroups is a pattern with an x for each escape and character class, so that what is left of "(" starts a group.
func patternGroups(pattern string) string {
	return characterClass.ReplaceAllLiteralString(patternEscape.ReplaceAllLiteralString(pattern, "x"), "x")
}

// patternEscapes reports whether a pattern escapes one of the characters.
func patternEscapes(pattern, characters string) bool {
	return slices.ContainsFunc(patternEscape.FindAllString(pattern, -1), func(escape string) bool {
		return strings.ContainsAny(escape[1:], characters)
	})
}

// isStrictPattern reports whether OpenAI's strict mode takes a pattern (spec §5.3).
func isStrictPattern(value any) bool {
	pattern, ok := value.(string)
	return ok && !patternEscapes(pattern, "bBk123456789") && !lookaround.MatchString(patternGroups(pattern))
}

// isDialectPattern reports whether OpenAI, Anthropic and Gemini all take a pattern (spec §5.2).
func isDialectPattern(value any) bool {
	pattern, ok := value.(string)
	return ok && isStrictPattern(pattern) && !patternEscapes(pattern, "pP") &&
		!specialGroup.MatchString(patternGroups(pattern))
}

// isOfType reports whether a value is a string, number, boolean or null of the JSON Schema type.
func isOfType(value any, ty string) bool {
	switch v := value.(type) {
	case nil:
		return ty == "null"
	case string:
		return ty == "string"
	case bool:
		return ty == "boolean"
	case json.Number:
		n, err := v.Float64()
		return ty == "number" || ty == "integer" && err == nil && n == math.Trunc(n)
	default:
		return false
	}
}

// isPlainValue reports whether a value is no object or list, and of one of types if there are any.
func isPlainValue(value any, types []string) bool {
	if isObjectOrArray(value) {
		return false
	}
	return len(types) == 0 || slices.ContainsFunc(types, func(ty string) bool { return isOfType(value, ty) })
}

func isPlainEnum(value any, types []string) bool {
	values, ok := value.([]any)
	return ok && len(values) > 0 && !slices.ContainsFunc(values, func(v any) bool { return !isPlainValue(v, types) })
}

// nodeTypes returns the types a node names, none when it has no type; false for a type that is not one.
func nodeTypes(node map[string]any) ([]string, bool) {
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
	types, ok := nodeTypes(obj)
	if !ok || !hasStrictForm(obj, types) {
		return false
	}
	if slices.Contains(types, "object") {
		level++
	}
	if level > maxStrictObjectLevels {
		return false
	}
	for key, value := range obj {
		if !isStrictKeyword(types, key) || !s.value(key, value, types, level) {
			return false
		}
	}
	return true
}

// hasStrictForm reports whether a node has what the strict mode asks of its types: a type, an enum or an anyOf, the
// items of an array, and a strict object.
func hasStrictForm(obj map[string]any, types []string) bool {
	_, hasEnum := obj["enum"]
	_, hasAnyOf := obj["anyOf"]
	if len(types) == 0 && !hasEnum && !hasAnyOf {
		return false
	}
	if _, hasItems := obj["items"]; !hasItems && slices.Contains(types, "array") {
		return false
	}
	return !slices.Contains(types, "object") || isStrictObject(obj)
}

// value reports whether the strict mode takes the value of a keyword; level counts the objects around it.
func (s strictSchema) value(key string, value any, types []string, level int) bool {
	switch key {
	case "enum":
		return isPlainEnum(value, types)
	case "const":
		return isPlainValue(value, types)
	case "format":
		return isAllowedFormat(value)
	case "pattern":
		return isStrictPattern(value)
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
	return ok && defined && definitionName.MatchString(name)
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
// output coercion (spec §5.4). It does not check the schema.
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
	if _, malformed := resp.FinishReason.(FinishReasonMalformedOutput); malformed {
		return nil, &CoercionError{Kind: CoercionErrMalformedOutput}
	}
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
