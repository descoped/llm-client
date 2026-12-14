package llmclient

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"slices"
)

// decodeStrictObject parses a JSON object strictly: rejects non-objects,
// rejects trailing tokens, and rejects any key not in allowed (case-sensitive).
func decodeStrictObject(data []byte, allowed map[string]struct{}) (map[string]json.RawMessage, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	var raw map[string]json.RawMessage
	if err := dec.Decode(&raw); err != nil {
		return nil, err
	}
	if raw == nil {
		return nil, fmt.Errorf("expected JSON object, got null")
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		return nil, fmt.Errorf("unexpected trailing JSON content")
	}
	for k := range raw {
		if _, ok := allowed[k]; !ok {
			return nil, fmt.Errorf("unknown field %q", k)
		}
	}
	return raw, nil
}

func decodeExactString(raw json.RawMessage) (string, error) {
	if isJSONNull(raw) {
		return "", fmt.Errorf("expected string, got null")
	}
	var s string
	if err := json.Unmarshal(raw, &s); err != nil {
		return "", err
	}
	return s, nil
}

func isJSONNull(raw json.RawMessage) bool {
	return bytes.Equal(bytes.TrimSpace(raw), []byte("null"))
}

func decodeJSONObjectMap(raw json.RawMessage) (map[string]any, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var m map[string]any
	if err := dec.Decode(&m); err != nil {
		return nil, err
	}
	if m == nil {
		return nil, fmt.Errorf("expected JSON object")
	}
	return m, nil
}

func decodeAnyPreserveNumbers(raw json.RawMessage) (any, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	return v, nil
}

func allowedKeys(keys ...string) map[string]struct{} {
	m := make(map[string]struct{}, len(keys))
	for _, k := range keys {
		m[k] = struct{}{}
	}
	return m
}

// Role is the closed message role vocabulary.
type Role string

const (
	RoleSystem    Role = "system"
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
)

func AllRoles() []Role {
	return []Role{RoleSystem, RoleUser, RoleAssistant}
}

func (r Role) IsValid() bool {
	switch r {
	case RoleSystem, RoleUser, RoleAssistant:
		return true
	}
	return false
}

func (r *Role) UnmarshalJSON(data []byte) error {
	var s string
	if err := json.Unmarshal(data, &s); err != nil {
		return err
	}
	v := Role(s)
	if !v.IsValid() {
		return fmt.Errorf("unknown role %q", s)
	}
	*r = v
	return nil
}

// ReasoningEffort is the closed reasoning effort vocabulary.
type ReasoningEffort string

const (
	ReasoningNone    ReasoningEffort = "none"
	ReasoningMinimal ReasoningEffort = "minimal"
	ReasoningLow     ReasoningEffort = "low"
	ReasoningMedium  ReasoningEffort = "medium"
	ReasoningHigh    ReasoningEffort = "high"
)

func AllReasoningEfforts() []ReasoningEffort {
	return []ReasoningEffort{
		ReasoningNone,
		ReasoningMinimal,
		ReasoningLow,
		ReasoningMedium,
		ReasoningHigh,
	}
}

func (e ReasoningEffort) IsValid() bool {
	switch e {
	case ReasoningNone, ReasoningMinimal, ReasoningLow, ReasoningMedium, ReasoningHigh:
		return true
	}
	return false
}

func (e *ReasoningEffort) UnmarshalJSON(data []byte) error {
	var s string
	if err := json.Unmarshal(data, &s); err != nil {
		return err
	}
	v := ReasoningEffort(s)
	if !v.IsValid() {
		return fmt.Errorf("unknown reasoning effort %q", s)
	}
	*e = v
	return nil
}

// ProviderCapability is the closed capability vocabulary (6 variants).
type ProviderCapability string

const (
	CapabilityBasicCompletion    ProviderCapability = "basic_completion"
	CapabilityStreaming          ProviderCapability = "streaming"
	CapabilityToolUse            ProviderCapability = "tool_use"
	CapabilityStructuredOutputs  ProviderCapability = "structured_outputs"
	CapabilityMultiTurnReasoning ProviderCapability = "multi_turn_reasoning"
	CapabilityPromptCaching      ProviderCapability = "prompt_caching"
)

func AllProviderCapabilities() []ProviderCapability {
	return []ProviderCapability{
		CapabilityBasicCompletion,
		CapabilityStreaming,
		CapabilityToolUse,
		CapabilityStructuredOutputs,
		CapabilityMultiTurnReasoning,
		CapabilityPromptCaching,
	}
}

func (c ProviderCapability) IsValid() bool {
	switch c {
	case CapabilityBasicCompletion,
		CapabilityStreaming,
		CapabilityToolUse,
		CapabilityStructuredOutputs,
		CapabilityMultiTurnReasoning,
		CapabilityPromptCaching:
		return true
	}
	return false
}

func (c *ProviderCapability) UnmarshalJSON(data []byte) error {
	var s string
	if err := json.Unmarshal(data, &s); err != nil {
		return err
	}
	v := ProviderCapability(s)
	if !v.IsValid() {
		return fmt.Errorf("unknown provider capability %q", s)
	}
	*c = v
	return nil
}

// CapabilitySet is a value-type set of ProviderCapability values.
type CapabilitySet map[ProviderCapability]struct{}

func NewCapabilitySet(caps ...ProviderCapability) CapabilitySet {
	s := make(CapabilitySet, len(caps))
	for _, c := range caps {
		s[c] = struct{}{}
	}
	return s
}

func (s CapabilitySet) Has(c ProviderCapability) bool {
	_, ok := s[c]
	return ok
}

func (s CapabilitySet) Clone() CapabilitySet {
	if s == nil {
		return nil
	}
	return maps.Clone(s)
}

func (s CapabilitySet) Sorted() []ProviderCapability {
	out := make([]ProviderCapability, 0, len(s))
	for c := range s {
		out = append(out, c)
	}
	slices.Sort(out)
	return out
}

func (s CapabilitySet) MarshalJSON() ([]byte, error) {
	return json.Marshal(s.Sorted())
}

func (s *CapabilitySet) UnmarshalJSON(data []byte) error {
	var arr []ProviderCapability
	if err := json.Unmarshal(data, &arr); err != nil {
		return err
	}
	*s = NewCapabilitySet(arr...)
	return nil
}

// ContentBlock is a closed sum type (5 variants) sealed by an unexported marker method.
type ContentBlock interface {
	isContentBlock()
	ContentBlockKind() string
}

type TextBlock struct {
	Text string
}

func (TextBlock) isContentBlock()          {}
func (TextBlock) ContentBlockKind() string { return "text" }

func (b TextBlock) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind string `json:"kind"`
		Text string `json:"text"`
	}{Kind: "text", Text: b.Text})
}

type ToolUseBlock struct {
	ID        string
	Name      string
	Input     map[string]any
	Signature *string
}

func (ToolUseBlock) isContentBlock()          {}
func (ToolUseBlock) ContentBlockKind() string { return "tool_use" }

func (b ToolUseBlock) MarshalJSON() ([]byte, error) {
	inp := b.Input
	if inp == nil {
		inp = map[string]any{}
	}
	return json.Marshal(struct {
		Kind      string         `json:"kind"`
		ID        string         `json:"id"`
		Name      string         `json:"name"`
		Input     map[string]any `json:"input"`
		Signature *string        `json:"signature,omitempty"`
	}{
		Kind:      "tool_use",
		ID:        b.ID,
		Name:      b.Name,
		Input:     inp,
		Signature: b.Signature,
	})
}

type ToolResultBlock struct {
	ToolUseID string
	Output    string
	IsError   bool
}

func (ToolResultBlock) isContentBlock()          {}
func (ToolResultBlock) ContentBlockKind() string { return "tool_result" }

func (b ToolResultBlock) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind      string `json:"kind"`
		ToolUseID string `json:"tool_use_id"`
		Output    string `json:"output"`
		IsError   bool   `json:"is_error"`
	}{
		Kind:      "tool_result",
		ToolUseID: b.ToolUseID,
		Output:    b.Output,
		IsError:   b.IsError,
	})
}

type ThinkingBlock struct {
	Text      string
	Signature *string
	Encrypted *string
}

func (ThinkingBlock) isContentBlock()          {}
func (ThinkingBlock) ContentBlockKind() string { return "thinking" }

func (b ThinkingBlock) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind      string  `json:"kind"`
		Text      string  `json:"text"`
		Signature *string `json:"signature,omitempty"`
		Encrypted *string `json:"encrypted,omitempty"`
	}{
		Kind:      "thinking",
		Text:      b.Text,
		Signature: b.Signature,
		Encrypted: b.Encrypted,
	})
}

type RedactedThinkingBlock struct {
	Data string
}

func (RedactedThinkingBlock) isContentBlock()          {}
func (RedactedThinkingBlock) ContentBlockKind() string { return "redacted_thinking" }

func (b RedactedThinkingBlock) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind string `json:"kind"`
		Data string `json:"data"`
	}{Kind: "redacted_thinking", Data: b.Data})
}

// UnmarshalContentBlock strictly decodes a tagged ContentBlock JSON object.
func UnmarshalContentBlock(data []byte) (ContentBlock, error) {
	var peek struct {
		Kind string `json:"kind"`
	}
	if err := json.Unmarshal(data, &peek); err != nil {
		return nil, err
	}
	switch peek.Kind {
	case "text":
		raw, err := decodeStrictObject(data, allowedKeys("kind", "text"))
		if err != nil {
			return nil, err
		}
		textRaw, ok := raw["text"]
		if !ok {
			return nil, fmt.Errorf("text block missing required field \"text\"")
		}
		text, err := decodeExactString(textRaw)
		if err != nil {
			return nil, err
		}
		return TextBlock{Text: text}, nil
	case "tool_use":
		raw, err := decodeStrictObject(data, allowedKeys("kind", "id", "name", "input", "signature"))
		if err != nil {
			return nil, err
		}
		idRaw, ok := raw["id"]
		if !ok {
			return nil, fmt.Errorf("tool_use block missing required field \"id\"")
		}
		id, err := decodeExactString(idRaw)
		if err != nil {
			return nil, err
		}
		nameRaw, ok := raw["name"]
		if !ok {
			return nil, fmt.Errorf("tool_use block missing required field \"name\"")
		}
		name, err := decodeExactString(nameRaw)
		if err != nil {
			return nil, err
		}
		inputRaw, ok := raw["input"]
		if !ok {
			return nil, fmt.Errorf("tool_use block missing required field \"input\"")
		}
		input, err := decodeJSONObjectMap(inputRaw)
		if err != nil {
			return nil, err
		}
		var sig *string
		if sigRaw, ok := raw["signature"]; ok && string(bytes.TrimSpace(sigRaw)) != "null" {
			s, err := decodeExactString(sigRaw)
			if err != nil {
				return nil, err
			}
			sig = &s
		}
		return ToolUseBlock{ID: id, Name: name, Input: input, Signature: sig}, nil
	case "tool_result":
		raw, err := decodeStrictObject(data, allowedKeys("kind", "tool_use_id", "output", "is_error"))
		if err != nil {
			return nil, err
		}
		tidRaw, ok := raw["tool_use_id"]
		if !ok {
			return nil, fmt.Errorf("tool_result block missing required field \"tool_use_id\"")
		}
		tid, err := decodeExactString(tidRaw)
		if err != nil {
			return nil, err
		}
		outRaw, ok := raw["output"]
		if !ok {
			return nil, fmt.Errorf("tool_result block missing required field \"output\"")
		}
		out, err := decodeExactString(outRaw)
		if err != nil {
			return nil, err
		}
		errRaw, ok := raw["is_error"]
		if !ok || isJSONNull(errRaw) {
			return nil, fmt.Errorf("tool_result block missing required field \"is_error\"")
		}
		var isErr bool
		if err := json.Unmarshal(errRaw, &isErr); err != nil {
			return nil, err
		}
		return ToolResultBlock{ToolUseID: tid, Output: out, IsError: isErr}, nil
	case "thinking":
		raw, err := decodeStrictObject(data, allowedKeys("kind", "text", "signature", "encrypted"))
		if err != nil {
			return nil, err
		}
		textRaw, ok := raw["text"]
		if !ok {
			return nil, fmt.Errorf("thinking block missing required field \"text\"")
		}
		text, err := decodeExactString(textRaw)
		if err != nil {
			return nil, err
		}
		var sig, enc *string
		if sigRaw, ok := raw["signature"]; ok && string(bytes.TrimSpace(sigRaw)) != "null" {
			s, err := decodeExactString(sigRaw)
			if err != nil {
				return nil, err
			}
			sig = &s
		}
		if encRaw, ok := raw["encrypted"]; ok && string(bytes.TrimSpace(encRaw)) != "null" {
			s, err := decodeExactString(encRaw)
			if err != nil {
				return nil, err
			}
			enc = &s
		}
		return ThinkingBlock{Text: text, Signature: sig, Encrypted: enc}, nil
	case "redacted_thinking":
		raw, err := decodeStrictObject(data, allowedKeys("kind", "data"))
		if err != nil {
			return nil, err
		}
		dataRaw, ok := raw["data"]
		if !ok {
			return nil, fmt.Errorf("redacted_thinking block missing required field \"data\"")
		}
		d, err := decodeExactString(dataRaw)
		if err != nil {
			return nil, err
		}
		return RedactedThinkingBlock{Data: d}, nil
	default:
		return nil, fmt.Errorf("unknown content block kind %q", peek.Kind)
	}
}

// Message represents a single conversation turn.
type Message struct {
	Role    Role
	Content []ContentBlock
}

func SystemMessage(text string) Message {
	return Message{Role: RoleSystem, Content: []ContentBlock{TextBlock{Text: text}}}
}

func UserMessage(text string) Message {
	return Message{Role: RoleUser, Content: []ContentBlock{TextBlock{Text: text}}}
}

func AssistantMessage(text string) Message {
	return Message{Role: RoleAssistant, Content: []ContentBlock{TextBlock{Text: text}}}
}

func (m Message) MarshalJSON() ([]byte, error) {
	content := m.Content
	if content == nil {
		content = []ContentBlock{}
	}
	return json.Marshal(struct {
		Role    Role           `json:"role"`
		Content []ContentBlock `json:"content"`
	}{Role: m.Role, Content: content})
}

func (m *Message) UnmarshalJSON(data []byte) error {
	raw, err := decodeStrictObject(data, allowedKeys("role", "content"))
	if err != nil {
		return err
	}
	roleRaw, ok := raw["role"]
	if !ok {
		return fmt.Errorf("message missing required field \"role\"")
	}
	var role Role
	if err := json.Unmarshal(roleRaw, &role); err != nil {
		return err
	}
	contentRaw, ok := raw["content"]
	if !ok {
		return fmt.Errorf("message missing required field \"content\"")
	}
	var rawBlocks []json.RawMessage
	if err := json.Unmarshal(contentRaw, &rawBlocks); err != nil {
		return err
	}
	if rawBlocks == nil {
		return fmt.Errorf("message content must be an array")
	}
	blocks := make([]ContentBlock, 0, len(rawBlocks))
	for _, rb := range rawBlocks {
		b, err := UnmarshalContentBlock(rb)
		if err != nil {
			return err
		}
		blocks = append(blocks, b)
	}
	m.Role = role
	m.Content = blocks
	return nil
}

// ToolDefinition declares a function tool callable by the model.
type ToolDefinition struct {
	Name        string
	Description string
	InputSchema any
}

func (t ToolDefinition) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Name        string `json:"name"`
		Description string `json:"description"`
		InputSchema any    `json:"input_schema"`
	}{
		Name:        t.Name,
		Description: t.Description,
		InputSchema: t.InputSchema,
	})
}

func (t *ToolDefinition) UnmarshalJSON(data []byte) error {
	raw, err := decodeStrictObject(data, allowedKeys("name", "description", "input_schema"))
	if err != nil {
		return err
	}
	nameRaw, ok := raw["name"]
	if !ok {
		return fmt.Errorf("tool definition missing required field \"name\"")
	}
	name, err := decodeExactString(nameRaw)
	if err != nil {
		return err
	}
	descRaw, ok := raw["description"]
	if !ok {
		return fmt.Errorf("tool definition missing required field \"description\"")
	}
	desc, err := decodeExactString(descRaw)
	if err != nil {
		return err
	}
	schemaRaw, ok := raw["input_schema"]
	if !ok {
		return fmt.Errorf("tool definition missing required field \"input_schema\"")
	}
	schema, err := decodeAnyPreserveNumbers(schemaRaw)
	if err != nil {
		return err
	}
	t.Name = name
	t.Description = desc
	t.InputSchema = schema
	return nil
}

// ToolChoice is a closed sum type (4 variants) sealed by an unexported marker method.
type ToolChoice interface {
	isToolChoice()
	ToolChoiceKind() string
}

type ToolChoiceAuto struct{}
type ToolChoiceNone struct{}
type ToolChoiceRequired struct{}
type ToolChoiceTool struct {
	Name string
}

func (ToolChoiceAuto) isToolChoice()     {}
func (ToolChoiceNone) isToolChoice()     {}
func (ToolChoiceRequired) isToolChoice() {}
func (ToolChoiceTool) isToolChoice()     {}

func (ToolChoiceAuto) ToolChoiceKind() string     { return "auto" }
func (ToolChoiceNone) ToolChoiceKind() string     { return "none" }
func (ToolChoiceRequired) ToolChoiceKind() string { return "required" }
func (ToolChoiceTool) ToolChoiceKind() string     { return "tool" }

func (ToolChoiceAuto) MarshalJSON() ([]byte, error)     { return []byte(`{"kind":"auto"}`), nil }
func (ToolChoiceNone) MarshalJSON() ([]byte, error)     { return []byte(`{"kind":"none"}`), nil }
func (ToolChoiceRequired) MarshalJSON() ([]byte, error) { return []byte(`{"kind":"required"}`), nil }
func (t ToolChoiceTool) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind string `json:"kind"`
		Name string `json:"name"`
	}{Kind: "tool", Name: t.Name})
}

func UnmarshalToolChoice(data []byte) (ToolChoice, error) {
	var peek struct {
		Kind string `json:"kind"`
	}
	if err := json.Unmarshal(data, &peek); err != nil {
		return nil, err
	}
	switch peek.Kind {
	case "auto":
		if _, err := decodeStrictObject(data, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return ToolChoiceAuto{}, nil
	case "none":
		if _, err := decodeStrictObject(data, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return ToolChoiceNone{}, nil
	case "required":
		if _, err := decodeStrictObject(data, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return ToolChoiceRequired{}, nil
	case "tool":
		raw, err := decodeStrictObject(data, allowedKeys("kind", "name"))
		if err != nil {
			return nil, err
		}
		nameRaw, ok := raw["name"]
		if !ok {
			return nil, fmt.Errorf("tool choice \"tool\" missing required field \"name\"")
		}
		name, err := decodeExactString(nameRaw)
		if err != nil {
			return nil, err
		}
		return ToolChoiceTool{Name: name}, nil
	default:
		return nil, fmt.Errorf("unknown tool_choice kind %q", peek.Kind)
	}
}

// ResponseFormat is a closed sum type (2 variants) sealed by an unexported marker method.
type ResponseFormat interface {
	isResponseFormat()
	ResponseFormatKind() string
}

type ResponseFormatAuto struct{}
type ResponseFormatJSONSchema struct {
	Name   string
	Schema any
}

func (ResponseFormatAuto) isResponseFormat()       {}
func (ResponseFormatJSONSchema) isResponseFormat() {}

func (ResponseFormatAuto) ResponseFormatKind() string       { return "auto" }
func (ResponseFormatJSONSchema) ResponseFormatKind() string { return "json_schema" }

func (ResponseFormatAuto) MarshalJSON() ([]byte, error) {
	return []byte(`{"kind":"auto"}`), nil
}

func (r ResponseFormatJSONSchema) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind   string `json:"kind"`
		Name   string `json:"name"`
		Schema any    `json:"schema"`
	}{Kind: "json_schema", Name: r.Name, Schema: r.Schema})
}

func UnmarshalResponseFormat(data []byte) (ResponseFormat, error) {
	var peek struct {
		Kind string `json:"kind"`
	}
	if err := json.Unmarshal(data, &peek); err != nil {
		return nil, err
	}
	switch peek.Kind {
	case "auto":
		if _, err := decodeStrictObject(data, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return ResponseFormatAuto{}, nil
	case "json_schema":
		raw, err := decodeStrictObject(data, allowedKeys("kind", "name", "schema"))
		if err != nil {
			return nil, err
		}
		nameRaw, ok := raw["name"]
		if !ok {
			return nil, fmt.Errorf("response_format json_schema missing required field \"name\"")
		}
		name, err := decodeExactString(nameRaw)
		if err != nil {
			return nil, err
		}
		schemaRaw, ok := raw["schema"]
		if !ok {
			return nil, fmt.Errorf("response_format json_schema missing required field \"schema\"")
		}
		schema, err := decodeAnyPreserveNumbers(schemaRaw)
		if err != nil {
			return nil, err
		}
		return ResponseFormatJSONSchema{Name: name, Schema: schema}, nil
	default:
		return nil, fmt.Errorf("unknown response_format kind %q", peek.Kind)
	}
}

// Sampling holds optional decoding parameters; absent fields are omitted on the wire.
type Sampling struct {
	Temperature *float64
	TopP        *float64
	TopK        *uint32
}

func (s Sampling) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Temperature *float64 `json:"temperature,omitempty"`
		TopP        *float64 `json:"top_p,omitempty"`
		TopK        *uint32  `json:"top_k,omitempty"`
	}{
		Temperature: s.Temperature,
		TopP:        s.TopP,
		TopK:        s.TopK,
	})
}

func (s *Sampling) UnmarshalJSON(data []byte) error {
	raw, err := decodeStrictObject(data, allowedKeys("temperature", "top_p", "top_k"))
	if err != nil {
		return err
	}
	var out Sampling
	if v, ok := raw["temperature"]; ok && string(bytes.TrimSpace(v)) != "null" {
		var f float64
		if err := json.Unmarshal(v, &f); err != nil {
			return err
		}
		out.Temperature = &f
	}
	if v, ok := raw["top_p"]; ok && string(bytes.TrimSpace(v)) != "null" {
		var f float64
		if err := json.Unmarshal(v, &f); err != nil {
			return err
		}
		out.TopP = &f
	}
	if v, ok := raw["top_k"]; ok && string(bytes.TrimSpace(v)) != "null" {
		var k uint32
		if err := json.Unmarshal(v, &k); err != nil {
			return err
		}
		out.TopK = &k
	}
	*s = out
	return nil
}

// LlmRequest is the normalized caller-supplied request passed to LlmProvider.
type LlmRequest struct {
	Model          string
	Messages       []Message
	MaxTokens      uint32
	Tools          []ToolDefinition
	ToolChoice     ToolChoice
	ResponseFormat ResponseFormat
	Sampling       Sampling
	Reasoning      *ReasoningEffort
}

func (r LlmRequest) MarshalJSON() ([]byte, error) {
	msgs := r.Messages
	if msgs == nil {
		msgs = []Message{}
	}
	tools := r.Tools
	if tools == nil {
		tools = []ToolDefinition{}
	}
	rf := r.ResponseFormat
	if rf == nil {
		rf = ResponseFormatAuto{}
	}
	return json.Marshal(struct {
		Model          string           `json:"model"`
		Messages       []Message        `json:"messages"`
		MaxTokens      uint32           `json:"max_tokens"`
		Tools          []ToolDefinition `json:"tools"`
		ToolChoice     ToolChoice       `json:"tool_choice,omitempty"`
		ResponseFormat ResponseFormat   `json:"response_format"`
		Sampling       Sampling         `json:"sampling"`
		Reasoning      *ReasoningEffort `json:"reasoning,omitempty"`
	}{
		Model:          r.Model,
		Messages:       msgs,
		MaxTokens:      r.MaxTokens,
		Tools:          tools,
		ToolChoice:     r.ToolChoice,
		ResponseFormat: rf,
		Sampling:       r.Sampling,
		Reasoning:      r.Reasoning,
	})
}

func (r *LlmRequest) UnmarshalJSON(data []byte) error {
	raw, err := decodeStrictObject(data, allowedKeys(
		"model",
		"messages",
		"max_tokens",
		"tools",
		"tool_choice",
		"response_format",
		"sampling",
		"reasoning",
	))
	if err != nil {
		return err
	}
	modelRaw, ok := raw["model"]
	if !ok {
		return fmt.Errorf("request missing required field \"model\"")
	}
	model, err := decodeExactString(modelRaw)
	if err != nil {
		return err
	}
	msgsRaw, ok := raw["messages"]
	if !ok {
		return fmt.Errorf("request missing required field \"messages\"")
	}
	var msgs []Message
	if err := json.Unmarshal(msgsRaw, &msgs); err != nil {
		return err
	}
	if msgs == nil {
		return fmt.Errorf("request messages must be an array")
	}
	maxRaw, ok := raw["max_tokens"]
	if !ok || isJSONNull(maxRaw) {
		return fmt.Errorf("request missing required field \"max_tokens\"")
	}
	var maxTokens uint32
	if err := json.Unmarshal(maxRaw, &maxTokens); err != nil {
		return err
	}
	tools := []ToolDefinition{}
	if toolsRaw, ok := raw["tools"]; ok && string(bytes.TrimSpace(toolsRaw)) != "null" {
		if err := json.Unmarshal(toolsRaw, &tools); err != nil {
			return err
		}
	}
	var tc ToolChoice
	if tcRaw, ok := raw["tool_choice"]; ok && string(bytes.TrimSpace(tcRaw)) != "null" {
		tc, err = UnmarshalToolChoice(tcRaw)
		if err != nil {
			return err
		}
	}
	var rf ResponseFormat = ResponseFormatAuto{}
	if rfRaw, ok := raw["response_format"]; ok && string(bytes.TrimSpace(rfRaw)) != "null" {
		rf, err = UnmarshalResponseFormat(rfRaw)
		if err != nil {
			return err
		}
	}
	var sampling Sampling
	if sRaw, ok := raw["sampling"]; ok && string(bytes.TrimSpace(sRaw)) != "null" {
		if err := json.Unmarshal(sRaw, &sampling); err != nil {
			return err
		}
	}
	var reasoning *ReasoningEffort
	if rRaw, ok := raw["reasoning"]; ok && string(bytes.TrimSpace(rRaw)) != "null" {
		var re ReasoningEffort
		if err := json.Unmarshal(rRaw, &re); err != nil {
			return err
		}
		reasoning = &re
	}
	*r = LlmRequest{
		Model:          model,
		Messages:       msgs,
		MaxTokens:      maxTokens,
		Tools:          tools,
		ToolChoice:     tc,
		ResponseFormat: rf,
		Sampling:       sampling,
		Reasoning:      reasoning,
	}
	return nil
}

// SafetyCategory is a closed sum type (11 variants) sealed by an unexported marker method.
type SafetyCategory interface {
	isSafetyCategory()
	SafetyCategoryKind() string
}

type SafetyCategorySafety struct{}
type SafetyCategoryRecitation struct{}
type SafetyCategoryBlocklist struct{}
type SafetyCategoryProhibitedContent struct{}
type SafetyCategorySensitivePII struct{}
type SafetyCategoryMalformedToolCall struct{}
type SafetyCategoryCyber struct{}
type SafetyCategoryBio struct{}
type SafetyCategoryFrontierLLM struct{}
type SafetyCategoryGeneralHarms struct{}
type SafetyCategoryOther struct {
	Reason string
}

func (SafetyCategorySafety) isSafetyCategory()            {}
func (SafetyCategoryRecitation) isSafetyCategory()        {}
func (SafetyCategoryBlocklist) isSafetyCategory()         {}
func (SafetyCategoryProhibitedContent) isSafetyCategory() {}
func (SafetyCategorySensitivePII) isSafetyCategory()      {}
func (SafetyCategoryMalformedToolCall) isSafetyCategory() {}
func (SafetyCategoryCyber) isSafetyCategory()             {}
func (SafetyCategoryBio) isSafetyCategory()               {}
func (SafetyCategoryFrontierLLM) isSafetyCategory()       {}
func (SafetyCategoryGeneralHarms) isSafetyCategory()      {}
func (SafetyCategoryOther) isSafetyCategory()             {}

func (SafetyCategorySafety) SafetyCategoryKind() string            { return "safety" }
func (SafetyCategoryRecitation) SafetyCategoryKind() string        { return "recitation" }
func (SafetyCategoryBlocklist) SafetyCategoryKind() string         { return "blocklist" }
func (SafetyCategoryProhibitedContent) SafetyCategoryKind() string { return "prohibited_content" }
func (SafetyCategorySensitivePII) SafetyCategoryKind() string      { return "sensitive_pii" }
func (SafetyCategoryMalformedToolCall) SafetyCategoryKind() string { return "malformed_tool_call" }
func (SafetyCategoryCyber) SafetyCategoryKind() string             { return "cyber" }
func (SafetyCategoryBio) SafetyCategoryKind() string               { return "bio" }
func (SafetyCategoryFrontierLLM) SafetyCategoryKind() string       { return "frontier_llm" }
func (SafetyCategoryGeneralHarms) SafetyCategoryKind() string      { return "general_harms" }
func (SafetyCategoryOther) SafetyCategoryKind() string             { return "other" }

func (SafetyCategorySafety) MarshalJSON() ([]byte, error) { return []byte(`{"kind":"safety"}`), nil }
func (SafetyCategoryRecitation) MarshalJSON() ([]byte, error) {
	return []byte(`{"kind":"recitation"}`), nil
}
func (SafetyCategoryBlocklist) MarshalJSON() ([]byte, error) {
	return []byte(`{"kind":"blocklist"}`), nil
}
func (SafetyCategoryProhibitedContent) MarshalJSON() ([]byte, error) {
	return []byte(`{"kind":"prohibited_content"}`), nil
}
func (SafetyCategorySensitivePII) MarshalJSON() ([]byte, error) {
	return []byte(`{"kind":"sensitive_pii"}`), nil
}
func (SafetyCategoryMalformedToolCall) MarshalJSON() ([]byte, error) {
	return []byte(`{"kind":"malformed_tool_call"}`), nil
}
func (SafetyCategoryCyber) MarshalJSON() ([]byte, error) { return []byte(`{"kind":"cyber"}`), nil }
func (SafetyCategoryBio) MarshalJSON() ([]byte, error)   { return []byte(`{"kind":"bio"}`), nil }
func (SafetyCategoryFrontierLLM) MarshalJSON() ([]byte, error) {
	return []byte(`{"kind":"frontier_llm"}`), nil
}
func (SafetyCategoryGeneralHarms) MarshalJSON() ([]byte, error) {
	return []byte(`{"kind":"general_harms"}`), nil
}
func (o SafetyCategoryOther) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind   string `json:"kind"`
		Reason string `json:"reason"`
	}{Kind: "other", Reason: o.Reason})
}

func UnmarshalSafetyCategory(data []byte) (SafetyCategory, error) {
	var peek struct {
		Kind string `json:"kind"`
	}
	if err := json.Unmarshal(data, &peek); err != nil {
		return nil, err
	}
	switch peek.Kind {
	case "safety":
		if _, err := decodeStrictObject(data, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return SafetyCategorySafety{}, nil
	case "recitation":
		if _, err := decodeStrictObject(data, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return SafetyCategoryRecitation{}, nil
	case "blocklist":
		if _, err := decodeStrictObject(data, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return SafetyCategoryBlocklist{}, nil
	case "prohibited_content":
		if _, err := decodeStrictObject(data, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return SafetyCategoryProhibitedContent{}, nil
	case "sensitive_pii":
		if _, err := decodeStrictObject(data, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return SafetyCategorySensitivePII{}, nil
	case "malformed_tool_call":
		if _, err := decodeStrictObject(data, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return SafetyCategoryMalformedToolCall{}, nil
	case "cyber":
		if _, err := decodeStrictObject(data, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return SafetyCategoryCyber{}, nil
	case "bio":
		if _, err := decodeStrictObject(data, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return SafetyCategoryBio{}, nil
	case "frontier_llm":
		if _, err := decodeStrictObject(data, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return SafetyCategoryFrontierLLM{}, nil
	case "general_harms":
		if _, err := decodeStrictObject(data, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return SafetyCategoryGeneralHarms{}, nil
	case "other":
		raw, err := decodeStrictObject(data, allowedKeys("kind", "reason"))
		if err != nil {
			return nil, err
		}
		rRaw, ok := raw["reason"]
		if !ok {
			return nil, fmt.Errorf("safety category \"other\" missing required field \"reason\"")
		}
		reason, err := decodeExactString(rRaw)
		if err != nil {
			return nil, err
		}
		return SafetyCategoryOther{Reason: reason}, nil
	default:
		return nil, fmt.Errorf("unknown safety category kind %q", peek.Kind)
	}
}

// FinishReason is a closed sum type (5 variants) sealed by an unexported marker method.
type FinishReason interface {
	isFinishReason()
	FinishReasonKind() string
}

type FinishReasonEndTurn struct{}
type FinishReasonMaxTokens struct{}
type FinishReasonStopSequence struct{}
type FinishReasonToolUse struct{}
type FinishReasonFiltered struct {
	Reason SafetyCategory
}

func (FinishReasonEndTurn) isFinishReason()      {}
func (FinishReasonMaxTokens) isFinishReason()    {}
func (FinishReasonStopSequence) isFinishReason() {}
func (FinishReasonToolUse) isFinishReason()      {}
func (FinishReasonFiltered) isFinishReason()     {}

func (FinishReasonEndTurn) FinishReasonKind() string      { return "end_turn" }
func (FinishReasonMaxTokens) FinishReasonKind() string    { return "max_tokens" }
func (FinishReasonStopSequence) FinishReasonKind() string { return "stop_sequence" }
func (FinishReasonToolUse) FinishReasonKind() string      { return "tool_use" }
func (FinishReasonFiltered) FinishReasonKind() string     { return "filtered" }

func (FinishReasonEndTurn) MarshalJSON() ([]byte, error) { return []byte(`{"kind":"end_turn"}`), nil }
func (FinishReasonMaxTokens) MarshalJSON() ([]byte, error) {
	return []byte(`{"kind":"max_tokens"}`), nil
}
func (FinishReasonStopSequence) MarshalJSON() ([]byte, error) {
	return []byte(`{"kind":"stop_sequence"}`), nil
}
func (FinishReasonToolUse) MarshalJSON() ([]byte, error) { return []byte(`{"kind":"tool_use"}`), nil }
func (f FinishReasonFiltered) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind   string         `json:"kind"`
		Reason SafetyCategory `json:"reason"`
	}{Kind: "filtered", Reason: f.Reason})
}

func UnmarshalFinishReason(data []byte) (FinishReason, error) {
	var peek struct {
		Kind string `json:"kind"`
	}
	if err := json.Unmarshal(data, &peek); err != nil {
		return nil, err
	}
	switch peek.Kind {
	case "end_turn":
		if _, err := decodeStrictObject(data, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return FinishReasonEndTurn{}, nil
	case "max_tokens":
		if _, err := decodeStrictObject(data, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return FinishReasonMaxTokens{}, nil
	case "stop_sequence":
		if _, err := decodeStrictObject(data, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return FinishReasonStopSequence{}, nil
	case "tool_use":
		if _, err := decodeStrictObject(data, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return FinishReasonToolUse{}, nil
	case "filtered":
		raw, err := decodeStrictObject(data, allowedKeys("kind", "reason"))
		if err != nil {
			return nil, err
		}
		rRaw, ok := raw["reason"]
		if !ok {
			return nil, fmt.Errorf("finish_reason \"filtered\" missing required field \"reason\"")
		}
		cat, err := UnmarshalSafetyCategory(rRaw)
		if err != nil {
			return nil, err
		}
		return FinishReasonFiltered{Reason: cat}, nil
	default:
		return nil, fmt.Errorf("unknown finish_reason kind %q", peek.Kind)
	}
}

// TokenUsage holds normalized token accounting for a model response.
type TokenUsage struct {
	InputTokens  uint64
	OutputTokens uint64
	CachedTokens uint64
}

func (u TokenUsage) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		InputTokens  uint64 `json:"input_tokens"`
		OutputTokens uint64 `json:"output_tokens"`
		CachedTokens uint64 `json:"cached_tokens"`
	}{
		InputTokens:  u.InputTokens,
		OutputTokens: u.OutputTokens,
		CachedTokens: u.CachedTokens,
	})
}

func (u *TokenUsage) UnmarshalJSON(data []byte) error {
	raw, err := decodeStrictObject(data, allowedKeys("input_tokens", "output_tokens", "cached_tokens"))
	if err != nil {
		return err
	}
	var out TokenUsage
	if v, ok := raw["input_tokens"]; ok {
		if err := json.Unmarshal(v, &out.InputTokens); err != nil {
			return err
		}
	}
	if v, ok := raw["output_tokens"]; ok {
		if err := json.Unmarshal(v, &out.OutputTokens); err != nil {
			return err
		}
	}
	if v, ok := raw["cached_tokens"]; ok {
		if err := json.Unmarshal(v, &out.CachedTokens); err != nil {
			return err
		}
	}
	*u = out
	return nil
}

// UpstreamRoute carries routing metadata reported by aggregators such as OpenRouter.
type UpstreamRoute struct {
	SettledCostUSD  *string
	ProviderReceipt *string
}

func (r UpstreamRoute) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		SettledCostUSD  *string `json:"settled_cost_usd,omitempty"`
		ProviderReceipt *string `json:"provider_receipt,omitempty"`
	}{
		SettledCostUSD:  r.SettledCostUSD,
		ProviderReceipt: r.ProviderReceipt,
	})
}

func (r *UpstreamRoute) UnmarshalJSON(data []byte) error {
	raw, err := decodeStrictObject(data, allowedKeys("settled_cost_usd", "provider_receipt"))
	if err != nil {
		return err
	}
	var out UpstreamRoute
	if v, ok := raw["settled_cost_usd"]; ok && string(bytes.TrimSpace(v)) != "null" {
		s, err := decodeExactString(v)
		if err != nil {
			return err
		}
		out.SettledCostUSD = &s
	}
	if v, ok := raw["provider_receipt"]; ok && string(bytes.TrimSpace(v)) != "null" {
		s, err := decodeExactString(v)
		if err != nil {
			return err
		}
		out.ProviderReceipt = &s
	}
	*r = out
	return nil
}

// LlmResponse is the normalized response returned by unary Dispatch or finalized from StreamAggregator.
type LlmResponse struct {
	Content       []ContentBlock
	FinishReason  FinishReason
	Usage         TokenUsage
	ModelID       string
	UpstreamRoute *UpstreamRoute
}

func (r LlmResponse) MarshalJSON() ([]byte, error) {
	content := r.Content
	if content == nil {
		content = []ContentBlock{}
	}
	return json.Marshal(struct {
		Content       []ContentBlock `json:"content"`
		FinishReason  FinishReason   `json:"finish_reason"`
		Usage         TokenUsage     `json:"usage"`
		ModelID       string         `json:"model_id"`
		UpstreamRoute *UpstreamRoute `json:"upstream_route,omitempty"`
	}{
		Content:       content,
		FinishReason:  r.FinishReason,
		Usage:         r.Usage,
		ModelID:       r.ModelID,
		UpstreamRoute: r.UpstreamRoute,
	})
}

func (r *LlmResponse) UnmarshalJSON(data []byte) error {
	raw, err := decodeStrictObject(data, allowedKeys(
		"content",
		"finish_reason",
		"usage",
		"model_id",
		"upstream_route",
	))
	if err != nil {
		return err
	}
	contentRaw, ok := raw["content"]
	if !ok {
		return fmt.Errorf("response missing required field \"content\"")
	}
	var rawBlocks []json.RawMessage
	if err := json.Unmarshal(contentRaw, &rawBlocks); err != nil {
		return err
	}
	blocks := make([]ContentBlock, 0, len(rawBlocks))
	for _, rb := range rawBlocks {
		b, err := UnmarshalContentBlock(rb)
		if err != nil {
			return err
		}
		blocks = append(blocks, b)
	}
	frRaw, ok := raw["finish_reason"]
	if !ok {
		return fmt.Errorf("response missing required field \"finish_reason\"")
	}
	fr, err := UnmarshalFinishReason(frRaw)
	if err != nil {
		return err
	}
	usageRaw, ok := raw["usage"]
	if !ok {
		return fmt.Errorf("response missing required field \"usage\"")
	}
	var usage TokenUsage
	if err := json.Unmarshal(usageRaw, &usage); err != nil {
		return err
	}
	modelRaw, ok := raw["model_id"]
	if !ok {
		return fmt.Errorf("response missing required field \"model_id\"")
	}
	modelID, err := decodeExactString(modelRaw)
	if err != nil {
		return err
	}
	var route *UpstreamRoute
	if routeRaw, ok := raw["upstream_route"]; ok && string(bytes.TrimSpace(routeRaw)) != "null" {
		var ur UpstreamRoute
		if err := json.Unmarshal(routeRaw, &ur); err != nil {
			return err
		}
		route = &ur
	}
	*r = LlmResponse{
		Content:       blocks,
		FinishReason:  fr,
		Usage:         usage,
		ModelID:       modelID,
		UpstreamRoute: route,
	}
	return nil
}

// ModelSpec describes a model entry in a caller-supplied catalog for routing.
type ModelSpec struct {
	Provider           string
	ID                 string
	Aliases            []string
	DisplayName        *string
	ContextWindow      uint64
	MaxOutput          uint64
	Capabilities       CapabilitySet
	SupportedReasoning []ReasoningEffort
}

func (m *ModelSpec) UnmarshalJSON(data []byte) error {
	raw, err := decodeStrictObject(data, allowedKeys(
		"provider",
		"id",
		"aliases",
		"display_name",
		"context_window",
		"max_output",
		"capabilities",
		"supported_reasoning",
	))
	if err != nil {
		return err
	}
	var out ModelSpec
	if v, ok := raw["provider"]; ok {
		if out.Provider, err = decodeExactString(v); err != nil {
			return err
		}
	} else {
		return fmt.Errorf("model_spec missing required field \"provider\"")
	}
	if v, ok := raw["id"]; ok {
		if out.ID, err = decodeExactString(v); err != nil {
			return err
		}
	} else {
		return fmt.Errorf("model_spec missing required field \"id\"")
	}
	if v, ok := raw["aliases"]; ok && string(bytes.TrimSpace(v)) != "null" {
		if err := json.Unmarshal(v, &out.Aliases); err != nil {
			return err
		}
	}
	if v, ok := raw["display_name"]; ok && string(bytes.TrimSpace(v)) != "null" {
		s, err := decodeExactString(v)
		if err != nil {
			return err
		}
		out.DisplayName = &s
	}
	if v, ok := raw["context_window"]; ok && !isJSONNull(v) {
		if err := json.Unmarshal(v, &out.ContextWindow); err != nil {
			return err
		}
	} else {
		return fmt.Errorf("model_spec missing required field \"context_window\"")
	}
	if v, ok := raw["max_output"]; ok && !isJSONNull(v) {
		if err := json.Unmarshal(v, &out.MaxOutput); err != nil {
			return err
		}
	} else {
		return fmt.Errorf("model_spec missing required field \"max_output\"")
	}
	if v, ok := raw["capabilities"]; ok {
		if err := json.Unmarshal(v, &out.Capabilities); err != nil {
			return err
		}
	} else {
		return fmt.Errorf("model_spec missing required field \"capabilities\"")
	}
	if v, ok := raw["supported_reasoning"]; ok && string(bytes.TrimSpace(v)) != "null" {
		if err := json.Unmarshal(v, &out.SupportedReasoning); err != nil {
			return err
		}
	}
	*m = out
	return nil
}

// ModelInfo describes a model returned by LlmProvider.ListModels.
type ModelInfo struct {
	ID            string
	DisplayName   *string
	ContextWindow *uint64
	MaxOutput     *uint64
	Capabilities  CapabilitySet
}

// ModelRequirements captures caller capability and context-window requirements.
type ModelRequirements struct {
	Capabilities     CapabilitySet
	MinContextWindow *uint64
}

// MissingCapabilities distinguishes capabilities not advertised by a model from
// those not honoured by an adapter.
type MissingCapabilities struct {
	Unstated   CapabilitySet
	Unhonoured CapabilitySet
}

func ComputeMissingCapabilities(required, stated, honoured CapabilitySet) *MissingCapabilities {
	unstated := NewCapabilitySet()
	unhonoured := NewCapabilitySet()
	for cap := range required {
		if !stated.Has(cap) {
			unstated[cap] = struct{}{}
		} else if !honoured.Has(cap) {
			unhonoured[cap] = struct{}{}
		}
	}
	if len(unstated) == 0 && len(unhonoured) == 0 {
		return nil
	}
	return &MissingCapabilities{
		Unstated:   unstated,
		Unhonoured: unhonoured,
	}
}

// StreamingChunk is a closed sum type (12 variants) sealed by an unexported marker method.
type StreamingChunk interface {
	isStreamingChunk()
	StreamingChunkKind() string
}

type TextDeltaChunk struct {
	Text string
}
type ThinkingDeltaChunk struct {
	Text string
}
type ThinkingSignatureChunk struct {
	Signature string
}
type ThinkingEncryptedChunk struct {
	Encrypted string
}
type RedactedThinkingChunk struct {
	Data string
}
type ToolUseStartChunk struct {
	ID   string
	Name string
}
type ToolUseDeltaChunk struct {
	PartialArgs string
}
type ToolUseSignatureChunk struct {
	Signature string
}
type ToolUseStopChunk struct{}
type MessageDeltaChunk struct {
	FinishReason FinishReason
	Usage        *TokenUsage
}
type ModelIDChunk struct {
	Model string
}
type UpstreamRouteChunk struct {
	Route UpstreamRoute
}

func (TextDeltaChunk) isStreamingChunk()         {}
func (ThinkingDeltaChunk) isStreamingChunk()     {}
func (ThinkingSignatureChunk) isStreamingChunk() {}
func (ThinkingEncryptedChunk) isStreamingChunk() {}
func (RedactedThinkingChunk) isStreamingChunk()  {}
func (ToolUseStartChunk) isStreamingChunk()      {}
func (ToolUseDeltaChunk) isStreamingChunk()      {}
func (ToolUseSignatureChunk) isStreamingChunk()  {}
func (ToolUseStopChunk) isStreamingChunk()       {}
func (MessageDeltaChunk) isStreamingChunk()      {}
func (ModelIDChunk) isStreamingChunk()           {}
func (UpstreamRouteChunk) isStreamingChunk()     {}

func (TextDeltaChunk) StreamingChunkKind() string         { return "text_delta" }
func (ThinkingDeltaChunk) StreamingChunkKind() string     { return "thinking_delta" }
func (ThinkingSignatureChunk) StreamingChunkKind() string { return "thinking_signature" }
func (ThinkingEncryptedChunk) StreamingChunkKind() string { return "thinking_encrypted" }
func (RedactedThinkingChunk) StreamingChunkKind() string  { return "redacted_thinking" }
func (ToolUseStartChunk) StreamingChunkKind() string      { return "tool_use_start" }
func (ToolUseDeltaChunk) StreamingChunkKind() string      { return "tool_use_delta" }
func (ToolUseSignatureChunk) StreamingChunkKind() string  { return "tool_use_signature" }
func (ToolUseStopChunk) StreamingChunkKind() string       { return "tool_use_stop" }
func (MessageDeltaChunk) StreamingChunkKind() string      { return "message_delta" }
func (ModelIDChunk) StreamingChunkKind() string           { return "model_id" }
func (UpstreamRouteChunk) StreamingChunkKind() string     { return "upstream_route" }

func (c TextDeltaChunk) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind string `json:"kind"`
		Text string `json:"text"`
	}{Kind: "text_delta", Text: c.Text})
}

func (c ThinkingDeltaChunk) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind string `json:"kind"`
		Text string `json:"text"`
	}{Kind: "thinking_delta", Text: c.Text})
}

func (c ThinkingSignatureChunk) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind      string `json:"kind"`
		Signature string `json:"signature"`
	}{Kind: "thinking_signature", Signature: c.Signature})
}

func (c ThinkingEncryptedChunk) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind      string `json:"kind"`
		Encrypted string `json:"encrypted"`
	}{Kind: "thinking_encrypted", Encrypted: c.Encrypted})
}

func (c RedactedThinkingChunk) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind string `json:"kind"`
		Data string `json:"data"`
	}{Kind: "redacted_thinking", Data: c.Data})
}

func (c ToolUseStartChunk) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind string `json:"kind"`
		ID   string `json:"id"`
		Name string `json:"name"`
	}{Kind: "tool_use_start", ID: c.ID, Name: c.Name})
}

func (c ToolUseDeltaChunk) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind        string `json:"kind"`
		PartialArgs string `json:"partial_args"`
	}{Kind: "tool_use_delta", PartialArgs: c.PartialArgs})
}

func (c ToolUseSignatureChunk) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind      string `json:"kind"`
		Signature string `json:"signature"`
	}{Kind: "tool_use_signature", Signature: c.Signature})
}

func (ToolUseStopChunk) MarshalJSON() ([]byte, error) {
	return []byte(`{"kind":"tool_use_stop"}`), nil
}

func (c MessageDeltaChunk) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind         string       `json:"kind"`
		FinishReason FinishReason `json:"finish_reason,omitempty"`
		Usage        *TokenUsage  `json:"usage,omitempty"`
	}{Kind: "message_delta", FinishReason: c.FinishReason, Usage: c.Usage})
}

func (c ModelIDChunk) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind  string `json:"kind"`
		Model string `json:"model"`
	}{Kind: "model_id", Model: c.Model})
}

func (c UpstreamRouteChunk) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind  string        `json:"kind"`
		Route UpstreamRoute `json:"route"`
	}{Kind: "upstream_route", Route: c.Route})
}

// UnmarshalStreamingChunk strictly decodes any of the 12 StreamingChunk variants.
func UnmarshalStreamingChunk(data []byte) (StreamingChunk, error) {
	var peek struct {
		Kind string `json:"kind"`
	}
	if err := json.Unmarshal(data, &peek); err != nil {
		return nil, err
	}
	switch peek.Kind {
	case "text_delta":
		raw, err := decodeStrictObject(data, allowedKeys("kind", "text"))
		if err != nil {
			return nil, err
		}
		v, ok := raw["text"]
		if !ok {
			return nil, fmt.Errorf("text_delta missing \"text\"")
		}
		s, err := decodeExactString(v)
		if err != nil {
			return nil, err
		}
		return TextDeltaChunk{Text: s}, nil
	case "thinking_delta":
		raw, err := decodeStrictObject(data, allowedKeys("kind", "text"))
		if err != nil {
			return nil, err
		}
		v, ok := raw["text"]
		if !ok {
			return nil, fmt.Errorf("thinking_delta missing \"text\"")
		}
		s, err := decodeExactString(v)
		if err != nil {
			return nil, err
		}
		return ThinkingDeltaChunk{Text: s}, nil
	case "thinking_signature":
		raw, err := decodeStrictObject(data, allowedKeys("kind", "signature"))
		if err != nil {
			return nil, err
		}
		v, ok := raw["signature"]
		if !ok {
			return nil, fmt.Errorf("thinking_signature missing \"signature\"")
		}
		s, err := decodeExactString(v)
		if err != nil {
			return nil, err
		}
		return ThinkingSignatureChunk{Signature: s}, nil
	case "thinking_encrypted":
		raw, err := decodeStrictObject(data, allowedKeys("kind", "encrypted"))
		if err != nil {
			return nil, err
		}
		v, ok := raw["encrypted"]
		if !ok {
			return nil, fmt.Errorf("thinking_encrypted missing \"encrypted\"")
		}
		s, err := decodeExactString(v)
		if err != nil {
			return nil, err
		}
		return ThinkingEncryptedChunk{Encrypted: s}, nil
	case "redacted_thinking":
		raw, err := decodeStrictObject(data, allowedKeys("kind", "data"))
		if err != nil {
			return nil, err
		}
		v, ok := raw["data"]
		if !ok {
			return nil, fmt.Errorf("redacted_thinking missing \"data\"")
		}
		s, err := decodeExactString(v)
		if err != nil {
			return nil, err
		}
		return RedactedThinkingChunk{Data: s}, nil
	case "tool_use_start":
		raw, err := decodeStrictObject(data, allowedKeys("kind", "id", "name"))
		if err != nil {
			return nil, err
		}
		idRaw, ok := raw["id"]
		if !ok {
			return nil, fmt.Errorf("tool_use_start missing \"id\"")
		}
		id, err := decodeExactString(idRaw)
		if err != nil {
			return nil, err
		}
		nameRaw, ok := raw["name"]
		if !ok {
			return nil, fmt.Errorf("tool_use_start missing \"name\"")
		}
		name, err := decodeExactString(nameRaw)
		if err != nil {
			return nil, err
		}
		return ToolUseStartChunk{ID: id, Name: name}, nil
	case "tool_use_delta":
		raw, err := decodeStrictObject(data, allowedKeys("kind", "partial_args"))
		if err != nil {
			return nil, err
		}
		v, ok := raw["partial_args"]
		if !ok {
			return nil, fmt.Errorf("tool_use_delta missing \"partial_args\"")
		}
		s, err := decodeExactString(v)
		if err != nil {
			return nil, err
		}
		return ToolUseDeltaChunk{PartialArgs: s}, nil
	case "tool_use_signature":
		raw, err := decodeStrictObject(data, allowedKeys("kind", "signature"))
		if err != nil {
			return nil, err
		}
		v, ok := raw["signature"]
		if !ok {
			return nil, fmt.Errorf("tool_use_signature missing \"signature\"")
		}
		s, err := decodeExactString(v)
		if err != nil {
			return nil, err
		}
		return ToolUseSignatureChunk{Signature: s}, nil
	case "tool_use_stop":
		if _, err := decodeStrictObject(data, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return ToolUseStopChunk{}, nil
	case "message_delta":
		raw, err := decodeStrictObject(data, allowedKeys("kind", "finish_reason", "usage"))
		if err != nil {
			return nil, err
		}
		var fr FinishReason
		if v, ok := raw["finish_reason"]; ok && string(bytes.TrimSpace(v)) != "null" {
			fr, err = UnmarshalFinishReason(v)
			if err != nil {
				return nil, err
			}
		}
		var usage *TokenUsage
		if v, ok := raw["usage"]; ok && string(bytes.TrimSpace(v)) != "null" {
			var u TokenUsage
			if err := json.Unmarshal(v, &u); err != nil {
				return nil, err
			}
			usage = &u
		}
		return MessageDeltaChunk{FinishReason: fr, Usage: usage}, nil
	case "model_id":
		raw, err := decodeStrictObject(data, allowedKeys("kind", "model"))
		if err != nil {
			return nil, err
		}
		v, ok := raw["model"]
		if !ok {
			return nil, fmt.Errorf("model_id missing \"model\"")
		}
		s, err := decodeExactString(v)
		if err != nil {
			return nil, err
		}
		return ModelIDChunk{Model: s}, nil
	case "upstream_route":
		raw, err := decodeStrictObject(data, allowedKeys("kind", "route"))
		if err != nil {
			return nil, err
		}
		v, ok := raw["route"]
		if !ok {
			return nil, fmt.Errorf("upstream_route missing \"route\"")
		}
		var ur UpstreamRoute
		if err := json.Unmarshal(v, &ur); err != nil {
			return nil, err
		}
		return UpstreamRouteChunk{Route: ur}, nil
	default:
		return nil, fmt.Errorf("unknown streaming chunk kind %q", peek.Kind)
	}
}
