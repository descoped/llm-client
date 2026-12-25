package llmclient

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"slices"
	"strings"
)

type unknownFieldError struct {
	field string
}

func (e *unknownFieldError) Error() string {
	return fmt.Sprintf("unknown field %q", e.field)
}

// decodeStrictObjectRaw parses a JSON object strictly using a dec.Token() loop:
// rejects non-objects, duplicate keys, malformed tokens, trailing tokens, and text that is not
// well-formed Unicode, which encoding/json would read as other text.
func decodeStrictObjectRaw(data []byte) (map[string]json.RawMessage, error) {
	if !rawJSONWellFormed(data) {
		return nil, errIllFormedJSON
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	tok, err := dec.Token()
	if err != nil {
		return nil, fmt.Errorf("expected JSON object: %w", err)
	}
	if delim, ok := tok.(json.Delim); !ok || delim != '{' {
		return nil, fmt.Errorf("expected JSON object, got %v", tok)
	}
	raw := make(map[string]json.RawMessage)
	for dec.More() {
		keyTok, err := dec.Token()
		if err != nil {
			return nil, fmt.Errorf("malformed JSON object key: %w", err)
		}
		key, ok := keyTok.(string)
		if !ok {
			return nil, fmt.Errorf("JSON object keys must be strings")
		}
		if _, dup := raw[key]; dup {
			return nil, fmt.Errorf("duplicate field %q", key)
		}
		var val json.RawMessage
		if err := dec.Decode(&val); err != nil {
			return nil, fmt.Errorf("malformed JSON object value for %q: %w", key, err)
		}
		raw[key] = val
	}
	endTok, err := dec.Token()
	if err != nil {
		return nil, fmt.Errorf("unterminated JSON object: %w", err)
	}
	if delim, ok := endTok.(json.Delim); !ok || delim != '}' {
		return nil, fmt.Errorf("expected '}' closing JSON object, got %v", endTok)
	}
	var trailing any
	if dec.Decode(&trailing) != io.EOF {
		return nil, fmt.Errorf("unexpected trailing JSON content")
	}
	return raw, nil
}

func checkAllowedKeys(raw map[string]json.RawMessage, allowed map[string]struct{}) error {
	keys := make([]string, 0, len(raw))
	for k := range raw {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	for _, k := range keys {
		if _, ok := allowed[k]; !ok {
			return &unknownFieldError{field: k}
		}
	}
	return nil
}

// decodeStrictObject parses a JSON object strictly: rejects non-objects,
// rejects duplicate keys, rejects trailing tokens, and rejects any key not in allowed
// (case-sensitive, sorted deterministically).
func decodeStrictObject(data []byte, allowed map[string]struct{}) (map[string]json.RawMessage, error) {
	raw, err := decodeStrictObjectRaw(data)
	if err != nil {
		return nil, err
	}
	if err := checkAllowedKeys(raw, allowed); err != nil {
		return nil, err
	}
	return raw, nil
}

func decodeTaggedObject(data []byte) (string, map[string]json.RawMessage, error) {
	raw, err := decodeStrictObjectRaw(data)
	if err != nil {
		return "", nil, err
	}
	kindRaw, ok := raw["kind"]
	if !ok {
		return "", nil, fmt.Errorf("missing required field \"kind\"")
	}
	kind, err := decodeExactString(kindRaw)
	if err != nil {
		return "", nil, fmt.Errorf("field \"kind\" must be a string: %w", err)
	}
	return kind, raw, nil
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
	var trailing any
	if dec.Decode(&trailing) != io.EOF {
		return nil, fmt.Errorf("unexpected trailing JSON content")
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
	var trailing any
	if dec.Decode(&trailing) != io.EOF {
		return nil, fmt.Errorf("unexpected trailing JSON content")
	}
	return v, nil
}

// decodeSchema keeps a JSON Schema as its text: a map would lose the order of its keys, which a model
// follows when it writes the answer (spec §7).
func decodeSchema(raw json.RawMessage) (json.RawMessage, error) {
	schema, err := decodeAnyPreserveNumbers(raw)
	if err != nil {
		return nil, err
	}
	if _, ok := schema.(map[string]any); !ok {
		return nil, fmt.Errorf("a JSON schema must be a JSON object")
	}
	return bytes.Clone(raw), nil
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
	s, err := decodeExactString(data)
	if err != nil {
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
	ReasoningXhigh   ReasoningEffort = "xhigh"
	ReasoningMax     ReasoningEffort = "max"
)

func AllReasoningEfforts() []ReasoningEffort {
	return []ReasoningEffort{
		ReasoningNone,
		ReasoningMinimal,
		ReasoningLow,
		ReasoningMedium,
		ReasoningHigh,
		ReasoningXhigh,
		ReasoningMax,
	}
}

func (e ReasoningEffort) IsValid() bool {
	switch e {
	case ReasoningNone, ReasoningMinimal, ReasoningLow, ReasoningMedium, ReasoningHigh, ReasoningXhigh, ReasoningMax:
		return true
	}
	return false
}

func (e *ReasoningEffort) UnmarshalJSON(data []byte) error {
	s, err := decodeExactString(data)
	if err != nil {
		return err
	}
	v := ReasoningEffort(s)
	if !v.IsValid() {
		return fmt.Errorf("unknown reasoning effort %q", s)
	}
	*e = v
	return nil
}

// ChatCapability is what a provider's Chat can send, the same for every model (spec §2.5): a closed vocabulary.
// A plain completion needs no capability: a provider that has a Chat can do one.
type ChatCapability string

const (
	CapabilityStreaming                     ChatCapability = "streaming"
	CapabilityToolUse                       ChatCapability = "tool_use"
	CapabilityStructuredOutputs             ChatCapability = "structured_outputs"
	CapabilityPromptCaching                 ChatCapability = "prompt_caching"
	CapabilityWebSearch                     ChatCapability = "web_search"
	CapabilityWebFetch                      ChatCapability = "web_fetch"
	CapabilityCodeExecution                 ChatCapability = "code_execution"
	CapabilityFileSearch                    ChatCapability = "file_search"
	CapabilityMCP                           ChatCapability = "mcp"
	CapabilityToolSearch                    ChatCapability = "tool_search"
	CapabilityComputerUse                   ChatCapability = "computer_use"
	CapabilityMultipleOpeningSystemMessages ChatCapability = "multiple_opening_system_messages"
	CapabilityLaterSystemMessage            ChatCapability = "later_system_message"
)

// AllChatCapabilities returns every ChatCapability, in the order of spec §2.5.
func AllChatCapabilities() []ChatCapability {
	return []ChatCapability{
		CapabilityStreaming,
		CapabilityToolUse,
		CapabilityStructuredOutputs,
		CapabilityPromptCaching,
		CapabilityWebSearch,
		CapabilityWebFetch,
		CapabilityCodeExecution,
		CapabilityFileSearch,
		CapabilityMCP,
		CapabilityToolSearch,
		CapabilityComputerUse,
		CapabilityMultipleOpeningSystemMessages,
		CapabilityLaterSystemMessage,
	}
}

func (c ChatCapability) IsValid() bool {
	switch c {
	case CapabilityStreaming,
		CapabilityToolUse,
		CapabilityStructuredOutputs,
		CapabilityPromptCaching,
		CapabilityWebSearch,
		CapabilityWebFetch,
		CapabilityCodeExecution,
		CapabilityFileSearch,
		CapabilityMCP,
		CapabilityToolSearch,
		CapabilityComputerUse,
		CapabilityMultipleOpeningSystemMessages,
		CapabilityLaterSystemMessage:
		return true
	}
	return false
}

func (c *ChatCapability) UnmarshalJSON(data []byte) error {
	s, err := decodeExactString(data)
	if err != nil {
		return err
	}
	v := ChatCapability(s)
	if !v.IsValid() {
		return fmt.Errorf("unknown chat capability %q", s)
	}
	*c = v
	return nil
}

// ChatCapabilitySet is a value-type set of ChatCapability values.
type ChatCapabilitySet map[ChatCapability]struct{}

func NewChatCapabilitySet(caps ...ChatCapability) ChatCapabilitySet {
	s := make(ChatCapabilitySet, len(caps))
	for _, c := range caps {
		s[c] = struct{}{}
	}
	return s
}

func (s ChatCapabilitySet) Has(c ChatCapability) bool {
	_, ok := s[c]
	return ok
}

func (s ChatCapabilitySet) Clone() ChatCapabilitySet {
	if s == nil {
		return nil
	}
	return maps.Clone(s)
}

func (s ChatCapabilitySet) Sorted() []ChatCapability {
	out := make([]ChatCapability, 0, len(s))
	for c := range s {
		out = append(out, c)
	}
	slices.Sort(out)
	return out
}

// MarshalJSON writes the set as a list in the order of AllChatCapabilities.
func (s ChatCapabilitySet) MarshalJSON() ([]byte, error) {
	list := make([]ChatCapability, 0, len(s))
	for _, capability := range AllChatCapabilities() {
		if s.Has(capability) {
			list = append(list, capability)
		}
	}
	return json.Marshal(list)
}

func (s *ChatCapabilitySet) UnmarshalJSON(data []byte) error {
	if isJSONNull(data) {
		return fmt.Errorf("capabilities must be an array, got null")
	}
	var rawItems []json.RawMessage
	if err := json.Unmarshal(data, &rawItems); err != nil {
		return err
	}
	if rawItems == nil {
		return fmt.Errorf("capabilities must be an array")
	}
	set := make(ChatCapabilitySet, len(rawItems))
	for _, item := range rawItems {
		var c ChatCapability
		if err := json.Unmarshal(item, &c); err != nil {
			return err
		}
		set[c] = struct{}{}
	}
	*s = set
	return nil
}

// ContentBlock is a closed sum type (8 variants) sealed by an unexported marker method.
type ContentBlock interface {
	isContentBlock()
	ContentBlockKind() string
}

type TextBlock struct {
	Text string
	// Citations are the sources the provider gives for this text; omitted from the JSON form when empty.
	Citations []Citation
	// Phase is what OpenAI says the text is, as it names it: "commentary", a remark on the way to the
	// answer, or "final_answer".
	Phase *string
	// Signature is Gemini's opaque signature of the text, which Google recommends to send back.
	Signature *string
}

func (TextBlock) isContentBlock()          { /* seals the ContentBlock union */ }
func (TextBlock) ContentBlockKind() string { return "text" }

func (b TextBlock) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind      string     `json:"kind"`
		Text      string     `json:"text"`
		Citations []Citation `json:"citations,omitempty"`
		Phase     *string    `json:"phase,omitempty"`
		Signature *string    `json:"signature,omitempty"`
	}{Kind: "text", Text: b.Text, Citations: b.Citations, Phase: b.Phase, Signature: b.Signature})
}

// MediaSource is where the bytes of an ImageBlock or a DocumentBlock come from: a closed sum type
// (Base64Source, URLSource) sealed by an unexported marker method.
type MediaSource interface {
	isMediaSource()
	MediaSourceKind() string
}

// Base64Source is the bytes themselves.
type Base64Source struct {
	// MediaType is the IANA media type, such as image/png.
	MediaType string
	// Data is the bytes in standard base64 with padding (RFC 4648 section 4).
	Data string
}

func (Base64Source) isMediaSource()          { /* seals the MediaSource union */ }
func (Base64Source) MediaSourceKind() string { return "base64" }

func (s Base64Source) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind      string `json:"kind"`
		MediaType string `json:"media_type"`
		Data      string `json:"data"`
	}{Kind: "base64", MediaType: s.MediaType, Data: s.Data})
}

// URLSource is a public address the provider fetches; the library never fetches it.
type URLSource struct {
	URL string
}

func (URLSource) isMediaSource()          { /* seals the MediaSource union */ }
func (URLSource) MediaSourceKind() string { return "url" }

func (s URLSource) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind string `json:"kind"`
		URL  string `json:"url"`
	}{Kind: "url", URL: s.URL})
}

func UnmarshalMediaSource(data []byte) (MediaSource, error) {
	kind, raw, err := decodeTaggedObject(data)
	if err != nil {
		return nil, err
	}
	required := func(key string) (string, error) {
		v, ok := raw[key]
		if !ok {
			return "", fmt.Errorf("%s source missing required field %q", kind, key)
		}
		return decodeExactString(v)
	}
	switch kind {
	case "base64":
		if err := checkAllowedKeys(raw, allowedKeys("kind", "media_type", "data")); err != nil {
			return nil, err
		}
		mediaType, err := required("media_type")
		if err != nil {
			return nil, err
		}
		content, err := required("data")
		if err != nil {
			return nil, err
		}
		return Base64Source{MediaType: mediaType, Data: content}, nil
	case "url":
		if err := checkAllowedKeys(raw, allowedKeys("kind", "url")); err != nil {
			return nil, err
		}
		url, err := required("url")
		if err != nil {
			return nil, err
		}
		return URLSource{URL: url}, nil
	default:
		return nil, fmt.Errorf("unknown media source kind %q", kind)
	}
}

// MediaBlock is a file for the model to read, in a RoleUser message or in the Media of a
// ToolResultBlock: ImageBlock or DocumentBlock.
type MediaBlock interface {
	ContentBlock
	isMediaBlock()
}

// ImageBlock is an image for the model to read.
type ImageBlock struct {
	Source MediaSource
}

func (ImageBlock) isContentBlock()          { /* seals the ContentBlock union */ }
func (ImageBlock) isMediaBlock()            { /* seals the MediaBlock union */ }
func (ImageBlock) ContentBlockKind() string { return "image" }

func (b ImageBlock) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind   string      `json:"kind"`
		Source MediaSource `json:"source"`
	}{Kind: "image", Source: b.Source})
}

// DocumentBlock is a PDF for the model to read.
type DocumentBlock struct {
	Source   MediaSource
	Filename *string
}

func (DocumentBlock) isContentBlock()          { /* seals the ContentBlock union */ }
func (DocumentBlock) isMediaBlock()            { /* seals the MediaBlock union */ }
func (DocumentBlock) ContentBlockKind() string { return "document" }

func (b DocumentBlock) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind     string      `json:"kind"`
		Source   MediaSource `json:"source"`
		Filename *string     `json:"filename,omitempty"`
	}{Kind: "document", Source: b.Source, Filename: b.Filename})
}

type ToolUseBlock struct {
	ID        string
	Name      string
	Input     map[string]any
	Signature *string
	// Toolset is the provider's own mark of a call that belongs to its computer use, not to
	// LlmRequest.Tools; nil for any other call.
	Toolset *string
	// Namespace is OpenAI's namespace of a call to a tool that tool search loaded, which OpenAI
	// requires back with the call; nil for any other call.
	Namespace *string
}

func (ToolUseBlock) isContentBlock()          { /* seals the ContentBlock union */ }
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
		Toolset   *string        `json:"toolset,omitempty"`
		Signature *string        `json:"signature,omitempty"`
		Namespace *string        `json:"namespace,omitempty"`
	}{
		Kind:      "tool_use",
		ID:        b.ID,
		Name:      b.Name,
		Input:     inp,
		Toolset:   b.Toolset,
		Signature: b.Signature,
		Namespace: b.Namespace,
	})
}

type ToolResultBlock struct {
	ToolUseID string
	Output    string
	IsError   bool
	// Media holds the images and documents the tool gave besides its text, such as a screenshot.
	Media []MediaBlock
	// Data is what the provider takes with a result in a form of its own, such as the open tabs of a
	// browser or a confirmed safety check; nil for none.
	Data map[string]any
}

func (ToolResultBlock) isContentBlock()          { /* seals the ContentBlock union */ }
func (ToolResultBlock) ContentBlockKind() string { return "tool_result" }

func (b ToolResultBlock) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind      string         `json:"kind"`
		ToolUseID string         `json:"tool_use_id"`
		Output    string         `json:"output"`
		IsError   bool           `json:"is_error"`
		Media     []MediaBlock   `json:"media,omitempty"`
		Data      map[string]any `json:"data,omitzero"`
	}{
		Kind:      "tool_result",
		ToolUseID: b.ToolUseID,
		Output:    b.Output,
		IsError:   b.IsError,
		Media:     b.Media,
		Data:      b.Data,
	})
}

type ThinkingBlock struct {
	Text      string
	Signature *string
	Encrypted *string
	// Provider is whose Signature or Encrypted it is; there whenever one of them is, else "".
	Provider ProviderKind
}

func (ThinkingBlock) isContentBlock()          { /* seals the ContentBlock union */ }
func (ThinkingBlock) ContentBlockKind() string { return "thinking" }

func (b ThinkingBlock) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind      string       `json:"kind"`
		Text      string       `json:"text"`
		Signature *string      `json:"signature,omitempty"`
		Encrypted *string      `json:"encrypted,omitempty"`
		Provider  ProviderKind `json:"provider,omitempty"`
	}{
		Kind:      "thinking",
		Text:      b.Text,
		Signature: b.Signature,
		Encrypted: b.Encrypted,
		Provider:  b.Provider,
	})
}

type RedactedThinkingBlock struct {
	Data string
}

func (RedactedThinkingBlock) isContentBlock()          { /* seals the ContentBlock union */ }
func (RedactedThinkingBlock) ContentBlockKind() string { return "redacted_thinking" }

func (b RedactedThinkingBlock) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind string `json:"kind"`
		Data string `json:"data"`
	}{Kind: "redacted_thinking", Data: b.Data})
}

// ProviderToolBlock is a piece of an answer in the provider's own JSON: what it did with a tool it runs
// itself, or a block that has no other kind here. Send it back unchanged; only the same provider reads it.
type ProviderToolBlock struct {
	Provider ProviderKind
	Data     map[string]any
}

func (ProviderToolBlock) isContentBlock()          { /* seals the ContentBlock union */ }
func (ProviderToolBlock) ContentBlockKind() string { return "provider_tool" }

func (b ProviderToolBlock) MarshalJSON() ([]byte, error) {
	return marshalProviderToolData(b.Provider, b.Data)
}

// decodeMediaBlocks decodes the media of a tool result; absent, null or empty is nil.
func decodeMediaBlocks(data json.RawMessage) ([]MediaBlock, error) {
	if len(data) == 0 || isJSONNull(data) {
		return nil, nil
	}
	var items []json.RawMessage
	if err := json.Unmarshal(data, &items); err != nil {
		return nil, err
	}
	var media []MediaBlock
	for _, item := range items {
		block, err := UnmarshalContentBlock(item)
		if err != nil {
			return nil, err
		}
		file, ok := block.(MediaBlock)
		if !ok {
			return nil, fmt.Errorf("the media of a tool result holds only image and document blocks")
		}
		media = append(media, file)
	}
	return media, nil
}

// UnmarshalContentBlock strictly decodes a tagged ContentBlock JSON object.
func UnmarshalContentBlock(data []byte) (ContentBlock, error) {
	kind, raw, err := decodeTaggedObject(data)
	if err != nil {
		return nil, err
	}
	switch kind {
	case "text":
		return unmarshalTextBlock(raw)
	case "image":
		return unmarshalImageBlock(raw)
	case "document":
		return unmarshalDocumentBlock(raw)
	case "tool_use":
		return unmarshalToolUseBlock(raw)
	case "tool_result":
		return unmarshalToolResultBlock(raw)
	case "thinking":
		return unmarshalThinkingBlock(raw)
	case "redacted_thinking":
		return unmarshalRedactedThinkingBlock(raw)
	case "provider_tool":
		provider, data, err := decodeProviderToolData(raw)
		if err != nil {
			return nil, err
		}
		return ProviderToolBlock{Provider: provider, Data: data}, nil
	default:
		return nil, fmt.Errorf("unknown content block kind %q", kind)
	}
}

// unmarshalTextBlock decodes the fields of a text block.
func unmarshalTextBlock(raw map[string]json.RawMessage) (ContentBlock, error) {
	if err := checkAllowedKeys(raw, allowedKeys("kind", "text", "citations", "phase", "signature")); err != nil {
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
	citations, err := decodeOptional[[]Citation](raw, "citations")
	if err != nil {
		return nil, err
	}
	phase, err := decodeOptional[string](raw, "phase")
	if err != nil {
		return nil, err
	}
	signature, err := decodeOptional[string](raw, "signature")
	if err != nil {
		return nil, err
	}
	block := TextBlock{Text: text, Phase: phase, Signature: signature}
	if citations != nil && len(*citations) > 0 {
		block.Citations = *citations
	}
	return block, nil
}

// unmarshalImageBlock decodes the fields of an image block.
func unmarshalImageBlock(raw map[string]json.RawMessage) (ContentBlock, error) {
	if err := checkAllowedKeys(raw, allowedKeys("kind", "source")); err != nil {
		return nil, err
	}
	sourceRaw, ok := raw["source"]
	if !ok {
		return nil, fmt.Errorf("image block missing required field \"source\"")
	}
	source, err := UnmarshalMediaSource(sourceRaw)
	if err != nil {
		return nil, err
	}
	return ImageBlock{Source: source}, nil
}

// unmarshalDocumentBlock decodes the fields of a document block.
func unmarshalDocumentBlock(raw map[string]json.RawMessage) (ContentBlock, error) {
	if err := checkAllowedKeys(raw, allowedKeys("kind", "source", "filename")); err != nil {
		return nil, err
	}
	sourceRaw, ok := raw["source"]
	if !ok {
		return nil, fmt.Errorf("document block missing required field \"source\"")
	}
	source, err := UnmarshalMediaSource(sourceRaw)
	if err != nil {
		return nil, err
	}
	var filename *string
	if nameRaw, ok := raw["filename"]; ok && !isJSONNull(nameRaw) {
		name, err := decodeExactString(nameRaw)
		if err != nil {
			return nil, err
		}
		filename = &name
	}
	return DocumentBlock{Source: source, Filename: filename}, nil
}

// unmarshalToolUseBlock decodes the fields of a tool_use block.
func unmarshalToolUseBlock(raw map[string]json.RawMessage) (ContentBlock, error) {
	if err := checkAllowedKeys(raw, allowedKeys("kind", "id", "name", "input", "toolset", "signature", "namespace")); err != nil {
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
	if sigRaw, ok := raw["signature"]; ok && !isJSONNull(sigRaw) {
		s, err := decodeExactString(sigRaw)
		if err != nil {
			return nil, err
		}
		sig = &s
	}
	toolset, err := decodeOptional[string](raw, "toolset")
	if err != nil {
		return nil, err
	}
	namespace, err := decodeOptionalString(raw, "namespace")
	if err != nil {
		return nil, err
	}
	return ToolUseBlock{ID: id, Name: name, Input: input, Signature: sig, Toolset: toolset, Namespace: namespace}, nil
}

// unmarshalToolResultBlock decodes the fields of a tool_result block.
func unmarshalToolResultBlock(raw map[string]json.RawMessage) (ContentBlock, error) {
	if err := checkAllowedKeys(raw, allowedKeys("kind", "tool_use_id", "output", "is_error", "media", "data")); err != nil {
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
	media, err := decodeMediaBlocks(raw["media"])
	if err != nil {
		return nil, err
	}
	var own map[string]any
	if dataRaw, ok := raw["data"]; ok && !isJSONNull(dataRaw) {
		own, err = decodeJSONObjectMap(dataRaw)
		if err != nil {
			return nil, err
		}
	}
	return ToolResultBlock{ToolUseID: tid, Output: out, IsError: isErr, Media: media, Data: own}, nil
}

// unmarshalThinkingBlock decodes the fields of a thinking block.
func unmarshalThinkingBlock(raw map[string]json.RawMessage) (ContentBlock, error) {
	if err := checkAllowedKeys(raw, allowedKeys("kind", "text", "signature", "encrypted", "provider")); err != nil {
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
	if sigRaw, ok := raw["signature"]; ok && !isJSONNull(sigRaw) {
		s, err := decodeExactString(sigRaw)
		if err != nil {
			return nil, err
		}
		sig = &s
	}
	if encRaw, ok := raw["encrypted"]; ok && !isJSONNull(encRaw) {
		s, err := decodeExactString(encRaw)
		if err != nil {
			return nil, err
		}
		enc = &s
	}
	block := ThinkingBlock{Text: text, Signature: sig, Encrypted: enc}
	if providerRaw, ok := raw["provider"]; ok && !isJSONNull(providerRaw) {
		if err := json.Unmarshal(providerRaw, &block.Provider); err != nil {
			return nil, err
		}
	}
	return block, nil
}

// unmarshalRedactedThinkingBlock decodes the fields of a redacted_thinking block.
func unmarshalRedactedThinkingBlock(raw map[string]json.RawMessage) (ContentBlock, error) {
	if err := checkAllowedKeys(raw, allowedKeys("kind", "data")); err != nil {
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

// ToolResultMessage constructs a user message containing a single non-error ToolResultBlock.
func ToolResultMessage(toolUseID, output string) Message {
	return Message{
		Role: RoleUser,
		Content: []ContentBlock{
			ToolResultBlock{
				ToolUseID: toolUseID,
				Output:    output,
				IsError:   false,
			},
		},
	}
}

// ToolErrorMessage constructs a user message containing a single is_error=true ToolResultBlock.
func ToolErrorMessage(toolUseID, errText string) Message {
	return Message{
		Role: RoleUser,
		Content: []ContentBlock{
			ToolResultBlock{
				ToolUseID: toolUseID,
				Output:    errText,
				IsError:   true,
			},
		},
	}
}

// ToolResultsMessage constructs a user message bundling one or more ToolResultBlock values
// in order for parallel tool execution. Fails closed with ErrKindConfiguration if blocks is empty.
func ToolResultsMessage(blocks ...ToolResultBlock) (Message, error) {
	if len(blocks) == 0 {
		return Message{}, NewConfigurationError("ToolResultsMessage requires at least one ToolResultBlock")
	}
	content := make([]ContentBlock, len(blocks))
	for i, b := range blocks {
		content[i] = b
	}
	return Message{
		Role:    RoleUser,
		Content: content,
	}, nil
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
	// InputSchema is the JSON Schema of the arguments: a map, a struct or a json.RawMessage. A map is sent
	// with its keys sorted; a struct or a json.RawMessage keeps its order, which a model follows.
	InputSchema any
	// Strict says whether the provider must hold the arguments to the schema (spec §5.3); nil
	// leaves the choice to the adapter.
	Strict *bool
	// DeferLoading set to true keeps the tool out of the model's context until a ToolSearchTool
	// finds it (spec §2.4); only true is sent.
	DeferLoading *bool
}

func (t ToolDefinition) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Name         string `json:"name"`
		Description  string `json:"description"`
		InputSchema  any    `json:"input_schema"`
		Strict       *bool  `json:"strict,omitempty"`
		DeferLoading *bool  `json:"defer_loading,omitempty"`
	}{
		Name:         t.Name,
		Description:  t.Description,
		InputSchema:  t.InputSchema,
		Strict:       t.Strict,
		DeferLoading: t.DeferLoading,
	})
}

func (t *ToolDefinition) UnmarshalJSON(data []byte) error {
	raw, err := decodeStrictObject(data, allowedKeys("name", "description", "input_schema", "strict", "defer_loading"))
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
	schema, err := decodeSchema(schemaRaw)
	if err != nil {
		return err
	}
	var strict *bool
	if strictRaw, ok := raw["strict"]; ok {
		if err := json.Unmarshal(strictRaw, &strict); err != nil {
			return fmt.Errorf("tool definition field \"strict\" must be a boolean: %w", err)
		}
	}
	var deferLoading *bool
	if deferRaw, ok := raw["defer_loading"]; ok {
		if err := json.Unmarshal(deferRaw, &deferLoading); err != nil {
			return fmt.Errorf("tool definition field \"defer_loading\" must be a boolean: %w", err)
		}
	}
	t.Name = name
	t.Description = desc
	t.InputSchema = schema
	t.Strict = strict
	t.DeferLoading = deferLoading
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

func (ToolChoiceAuto) isToolChoice()     { /* seals the ToolChoice union */ }
func (ToolChoiceNone) isToolChoice()     { /* seals the ToolChoice union */ }
func (ToolChoiceRequired) isToolChoice() { /* seals the ToolChoice union */ }
func (ToolChoiceTool) isToolChoice()     { /* seals the ToolChoice union */ }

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
	kind, raw, err := decodeTaggedObject(data)
	if err != nil {
		return nil, err
	}
	switch kind {
	case "auto":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return ToolChoiceAuto{}, nil
	case "none":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return ToolChoiceNone{}, nil
	case "required":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return ToolChoiceRequired{}, nil
	case "tool":
		if err := checkAllowedKeys(raw, allowedKeys("kind", "name")); err != nil {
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
		return nil, fmt.Errorf("unknown tool_choice kind %q", kind)
	}
}

// ResponseFormat is a closed sum type (2 variants) sealed by an unexported marker method.
type ResponseFormat interface {
	isResponseFormat()
	ResponseFormatKind() string
}

type ResponseFormatAuto struct{}
type ResponseFormatJSONSchema struct {
	Name string
	// Schema is a map, a struct or a json.RawMessage. A map is sent with its keys sorted; a struct or a
	// json.RawMessage keeps its order, which a model follows when it writes the answer.
	Schema any
}

func (ResponseFormatAuto) isResponseFormat()       { /* seals the ResponseFormat union */ }
func (ResponseFormatJSONSchema) isResponseFormat() { /* seals the ResponseFormat union */ }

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
	kind, raw, err := decodeTaggedObject(data)
	if err != nil {
		return nil, err
	}
	switch kind {
	case "auto":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return ResponseFormatAuto{}, nil
	case "json_schema":
		if err := checkAllowedKeys(raw, allowedKeys("kind", "name", "schema")); err != nil {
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
		schema, err := decodeSchema(schemaRaw)
		if err != nil {
			return nil, err
		}
		return ResponseFormatJSONSchema{Name: name, Schema: schema}, nil
	default:
		return nil, fmt.Errorf("unknown response_format kind %q", kind)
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
	if out.TopK, err = decodeOptionalCount(raw, "top_k"); err != nil {
		return err
	}
	*s = out
	return nil
}

// LlmRequest is the normalized caller-supplied request passed to Chat.Dispatch and Chat.DispatchStream.
type LlmRequest struct {
	Model          string
	Messages       []Message
	MaxTokens      uint32
	Tools          []ToolDefinition
	ToolChoice     ToolChoice
	ResponseFormat ResponseFormat
	Sampling       Sampling
	Reasoning      *ReasoningEffort
	// PromptCaching asks the provider to cache the prompt (spec §7); omitted from the JSON form when false.
	PromptCaching bool
	// ProviderTools are tools the provider runs itself, each kind at most once; omitted from the
	// JSON form when empty.
	ProviderTools []ProviderTool
	// ComputerUse gives the model actions on a screen that the caller carries out; nil for none.
	ComputerUse *ComputerUse
	// ProviderOptions are settings of the provider that the request has no field for, by its own names (spec §7).
	ProviderOptions map[string]any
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
		Model           string           `json:"model"`
		Messages        []Message        `json:"messages"`
		MaxTokens       uint32           `json:"max_tokens"`
		Tools           []ToolDefinition `json:"tools"`
		ToolChoice      ToolChoice       `json:"tool_choice,omitempty"`
		ResponseFormat  ResponseFormat   `json:"response_format"`
		Sampling        Sampling         `json:"sampling"`
		Reasoning       *ReasoningEffort `json:"reasoning,omitempty"`
		PromptCaching   bool             `json:"prompt_caching,omitempty"`
		ProviderTools   []ProviderTool   `json:"provider_tools,omitempty"`
		ComputerUse     *ComputerUse     `json:"computer_use,omitempty"`
		ProviderOptions map[string]any   `json:"provider_options,omitempty"`
	}{
		Model:           r.Model,
		Messages:        msgs,
		MaxTokens:       r.MaxTokens,
		Tools:           tools,
		ToolChoice:      r.ToolChoice,
		ResponseFormat:  rf,
		Sampling:        r.Sampling,
		Reasoning:       r.Reasoning,
		PromptCaching:   r.PromptCaching,
		ProviderTools:   r.ProviderTools,
		ComputerUse:     r.ComputerUse,
		ProviderOptions: r.ProviderOptions,
	})
}

// UnmarshalJSON strictly decodes the JSON form; a refusal is a configuration error (spec §1.5).
func (r *LlmRequest) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("LlmRequest", &err)
	raw, err := decodeStrictObject(data, allowedKeys(
		"model",
		"messages",
		"max_tokens",
		"tools",
		"tool_choice",
		"response_format",
		"sampling",
		"reasoning",
		"prompt_caching",
		"provider_tools",
		"computer_use",
		"provider_options",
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
	maxTokens, err := decodeOptionalCount(raw, "max_tokens")
	if err != nil {
		return err
	}
	if maxTokens == nil {
		return fmt.Errorf("request missing required field \"max_tokens\"")
	}
	tools := []ToolDefinition{}
	if toolsRaw, ok := nonNullField(raw, "tools"); ok {
		if err := json.Unmarshal(toolsRaw, &tools); err != nil {
			return err
		}
	}
	var tc ToolChoice
	if tcRaw, ok := nonNullField(raw, "tool_choice"); ok {
		tc, err = UnmarshalToolChoice(tcRaw)
		if err != nil {
			return err
		}
	}
	var rf ResponseFormat = ResponseFormatAuto{}
	if rfRaw, ok := nonNullField(raw, "response_format"); ok {
		rf, err = UnmarshalResponseFormat(rfRaw)
		if err != nil {
			return err
		}
	}
	var sampling Sampling
	if sRaw, ok := nonNullField(raw, "sampling"); ok {
		if err := json.Unmarshal(sRaw, &sampling); err != nil {
			return err
		}
	}
	var reasoning *ReasoningEffort
	if rRaw, ok := nonNullField(raw, "reasoning"); ok {
		var re ReasoningEffort
		if err := json.Unmarshal(rRaw, &re); err != nil {
			return err
		}
		reasoning = &re
	}
	var promptCaching bool
	if pcRaw, ok := raw["prompt_caching"]; ok {
		if err := json.Unmarshal(pcRaw, &promptCaching); err != nil {
			return err
		}
	}
	rawProviderTools, err := decodeOptional[[]json.RawMessage](raw, "provider_tools")
	if err != nil {
		return err
	}
	var providerTools []ProviderTool
	if rawProviderTools != nil {
		for _, item := range *rawProviderTools {
			tool, err := UnmarshalProviderTool(item)
			if err != nil {
				return err
			}
			providerTools = append(providerTools, tool)
		}
	}
	computerUse, err := decodeOptional[ComputerUse](raw, "computer_use")
	if err != nil {
		return err
	}
	providerOptions, err := decodeProviderOptions(raw)
	if err != nil {
		return err
	}
	*r = LlmRequest{
		Model:           model,
		Messages:        msgs,
		MaxTokens:       *maxTokens,
		Tools:           tools,
		ToolChoice:      tc,
		ResponseFormat:  rf,
		Sampling:        sampling,
		Reasoning:       reasoning,
		PromptCaching:   promptCaching,
		ProviderTools:   providerTools,
		ComputerUse:     computerUse,
		ProviderOptions: providerOptions,
	}
	return nil
}

// nonNullField returns the value of key when raw has it and it is not JSON null.
func nonNullField(raw map[string]json.RawMessage, key string) (json.RawMessage, bool) {
	value, ok := raw[key]
	return value, ok && !isJSONNull(value)
}

// SafetyCategory is a closed sum type (10 variants) sealed by an unexported marker method.
type SafetyCategory interface {
	isSafetyCategory()
	SafetyCategoryKind() string
}

type SafetyCategorySafety struct{}
type SafetyCategoryRecitation struct{}
type SafetyCategoryBlocklist struct{}
type SafetyCategoryProhibitedContent struct{}
type SafetyCategorySensitivePII struct{}
type SafetyCategoryCyber struct{}
type SafetyCategoryBio struct{}
type SafetyCategoryFrontierLLM struct{}
type SafetyCategoryGeneralHarms struct{}
type SafetyCategoryOther struct {
	Reason string
}

func (SafetyCategorySafety) isSafetyCategory()            { /* seals the SafetyCategory union */ }
func (SafetyCategoryRecitation) isSafetyCategory()        { /* seals the SafetyCategory union */ }
func (SafetyCategoryBlocklist) isSafetyCategory()         { /* seals the SafetyCategory union */ }
func (SafetyCategoryProhibitedContent) isSafetyCategory() { /* seals the SafetyCategory union */ }
func (SafetyCategorySensitivePII) isSafetyCategory()      { /* seals the SafetyCategory union */ }
func (SafetyCategoryCyber) isSafetyCategory()             { /* seals the SafetyCategory union */ }
func (SafetyCategoryBio) isSafetyCategory()               { /* seals the SafetyCategory union */ }
func (SafetyCategoryFrontierLLM) isSafetyCategory()       { /* seals the SafetyCategory union */ }
func (SafetyCategoryGeneralHarms) isSafetyCategory()      { /* seals the SafetyCategory union */ }
func (SafetyCategoryOther) isSafetyCategory()             { /* seals the SafetyCategory union */ }

func (SafetyCategorySafety) SafetyCategoryKind() string            { return "safety" }
func (SafetyCategoryRecitation) SafetyCategoryKind() string        { return "recitation" }
func (SafetyCategoryBlocklist) SafetyCategoryKind() string         { return "blocklist" }
func (SafetyCategoryProhibitedContent) SafetyCategoryKind() string { return "prohibited_content" }
func (SafetyCategorySensitivePII) SafetyCategoryKind() string      { return "sensitive_pii" }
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
	kind, raw, err := decodeTaggedObject(data)
	if err != nil {
		return nil, err
	}
	switch kind {
	case "safety":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return SafetyCategorySafety{}, nil
	case "recitation":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return SafetyCategoryRecitation{}, nil
	case "blocklist":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return SafetyCategoryBlocklist{}, nil
	case "prohibited_content":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return SafetyCategoryProhibitedContent{}, nil
	case "sensitive_pii":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return SafetyCategorySensitivePII{}, nil
	case "cyber":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return SafetyCategoryCyber{}, nil
	case "bio":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return SafetyCategoryBio{}, nil
	case "frontier_llm":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return SafetyCategoryFrontierLLM{}, nil
	case "general_harms":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return SafetyCategoryGeneralHarms{}, nil
	case "other":
		if err := checkAllowedKeys(raw, allowedKeys("kind", "reason")); err != nil {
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
		return nil, fmt.Errorf("unknown safety category kind %q", kind)
	}
}

// FinishReason is a closed sum type (7 variants) sealed by an unexported marker method.
type FinishReason interface {
	isFinishReason()
	FinishReasonKind() string
}

type FinishReasonEndTurn struct{}
type FinishReasonMaxTokens struct{}
type FinishReasonStopSequence struct{}
type FinishReasonToolUse struct{}

// FinishReasonPaused means the provider stopped in the middle of its own tool calls. Send the answer
// back as the last message to continue it.
type FinishReasonPaused struct{}

// FinishReasonMalformedOutput means the provider says that the output broke the form it had to have: the
// schema of the request, or that of a tool call. Discard the answer and run none of its tool calls.
type FinishReasonMalformedOutput struct{}
type FinishReasonFiltered struct {
	Reason SafetyCategory
}

func (FinishReasonEndTurn) isFinishReason()         { /* seals the FinishReason union */ }
func (FinishReasonMaxTokens) isFinishReason()       { /* seals the FinishReason union */ }
func (FinishReasonStopSequence) isFinishReason()    { /* seals the FinishReason union */ }
func (FinishReasonToolUse) isFinishReason()         { /* seals the FinishReason union */ }
func (FinishReasonPaused) isFinishReason()          { /* seals the FinishReason union */ }
func (FinishReasonMalformedOutput) isFinishReason() { /* seals the FinishReason union */ }
func (FinishReasonFiltered) isFinishReason()        { /* seals the FinishReason union */ }

func (FinishReasonEndTurn) FinishReasonKind() string         { return "end_turn" }
func (FinishReasonMaxTokens) FinishReasonKind() string       { return "max_tokens" }
func (FinishReasonStopSequence) FinishReasonKind() string    { return "stop_sequence" }
func (FinishReasonToolUse) FinishReasonKind() string         { return "tool_use" }
func (FinishReasonPaused) FinishReasonKind() string          { return "paused" }
func (FinishReasonMalformedOutput) FinishReasonKind() string { return "malformed_output" }
func (FinishReasonFiltered) FinishReasonKind() string        { return "filtered" }

func (FinishReasonEndTurn) MarshalJSON() ([]byte, error) { return []byte(`{"kind":"end_turn"}`), nil }
func (FinishReasonMaxTokens) MarshalJSON() ([]byte, error) {
	return []byte(`{"kind":"max_tokens"}`), nil
}
func (FinishReasonStopSequence) MarshalJSON() ([]byte, error) {
	return []byte(`{"kind":"stop_sequence"}`), nil
}
func (FinishReasonToolUse) MarshalJSON() ([]byte, error) { return []byte(`{"kind":"tool_use"}`), nil }
func (FinishReasonPaused) MarshalJSON() ([]byte, error)  { return []byte(`{"kind":"paused"}`), nil }
func (FinishReasonMalformedOutput) MarshalJSON() ([]byte, error) {
	return []byte(`{"kind":"malformed_output"}`), nil
}
func (f FinishReasonFiltered) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind   string         `json:"kind"`
		Reason SafetyCategory `json:"reason"`
	}{Kind: "filtered", Reason: f.Reason})
}

func UnmarshalFinishReason(data []byte) (FinishReason, error) {
	kind, raw, err := decodeTaggedObject(data)
	if err != nil {
		return nil, err
	}
	switch kind {
	case "end_turn":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return FinishReasonEndTurn{}, nil
	case "max_tokens":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return FinishReasonMaxTokens{}, nil
	case "stop_sequence":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return FinishReasonStopSequence{}, nil
	case "tool_use":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return FinishReasonToolUse{}, nil
	case "paused":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return FinishReasonPaused{}, nil
	case "malformed_output":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return FinishReasonMalformedOutput{}, nil
	case "filtered":
		if err := checkAllowedKeys(raw, allowedKeys("kind", "reason")); err != nil {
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
		return nil, fmt.Errorf("unknown finish_reason kind %q", kind)
	}
}

// TokenUsage is what the provider counted for one call; a field is nil when the provider does not report it, never 0.
type TokenUsage struct {
	InputTokens  *uint64 `json:"input_tokens,omitempty"`
	OutputTokens *uint64 `json:"output_tokens,omitempty"`
	// CachedTokens is the part of InputTokens read from the provider's cache.
	CachedTokens *uint64 `json:"cached_tokens,omitempty"`
	// CacheWriteTokens is the part of InputTokens written to the provider's cache; CachedTokens does not include it.
	CacheWriteTokens *uint64 `json:"cache_write_tokens,omitempty"`
	// WebSearchRequests is the number of searches the provider reports.
	WebSearchRequests *uint64 `json:"web_search_requests,omitempty"`
	// Vendor holds what else the provider's usage says, as received, by the provider's own names; numbers keep
	// their digits. Empty when there is nothing, and always in the events of an observer or a limiter.
	Vendor map[string]any `json:"vendor,omitempty"`
}

// counts is a copy without the Vendor, as an event and a limiter get it (spec §6.5).
func (u *TokenUsage) counts() *TokenUsage {
	return &TokenUsage{
		InputTokens:       clonePointer(u.InputTokens),
		OutputTokens:      clonePointer(u.OutputTokens),
		CachedTokens:      clonePointer(u.CachedTokens),
		CacheWriteTokens:  clonePointer(u.CacheWriteTokens),
		WebSearchRequests: clonePointer(u.WebSearchRequests),
	}
}

// hasCount reports whether the provider reported any count.
func (u *TokenUsage) hasCount() bool {
	return u.InputTokens != nil || u.OutputTokens != nil || u.CachedTokens != nil || u.CacheWriteTokens != nil ||
		u.WebSearchRequests != nil
}

func (u *TokenUsage) UnmarshalJSON(data []byte) error {
	raw, err := decodeStrictObject(data, allowedKeys(
		"input_tokens", "output_tokens", "cached_tokens", "cache_write_tokens", "web_search_requests", "vendor"))
	if err != nil {
		return err
	}
	var out TokenUsage
	if out.InputTokens, err = decodeOptionalInteger(raw, "input_tokens"); err != nil {
		return err
	}
	if out.OutputTokens, err = decodeOptionalInteger(raw, "output_tokens"); err != nil {
		return err
	}
	if out.CachedTokens, err = decodeOptionalInteger(raw, "cached_tokens"); err != nil {
		return err
	}
	if out.CacheWriteTokens, err = decodeOptionalInteger(raw, "cache_write_tokens"); err != nil {
		return err
	}
	if out.WebSearchRequests, err = decodeOptionalInteger(raw, "web_search_requests"); err != nil {
		return err
	}
	if out.Vendor, err = decodeOptionalObject(raw, "vendor"); err != nil {
		return err
	}
	if !out.hasCount() {
		return errors.New("TokenUsage must have a count")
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
	Content      []ContentBlock
	FinishReason FinishReason
	// Usage is nil when the provider reports no count.
	Usage   *TokenUsage
	ModelID string
	// ServiceTier is the service tier the provider says served the call, in its own word; nil when it names none.
	ServiceTier   *string
	UpstreamRoute *UpstreamRoute
}

// Text concatenates all TextBlock entries in wire order ("" if none).
func (r LlmResponse) Text() string {
	var out strings.Builder
	for _, block := range r.Content {
		switch b := block.(type) {
		case TextBlock:
			out.WriteString(b.Text)
		case ImageBlock, DocumentBlock, ToolUseBlock, ToolResultBlock, ThinkingBlock, RedactedThinkingBlock, ProviderToolBlock:
		}
	}
	return out.String()
}

// Thinking concatenates all ThinkingBlock.Text entries in wire order ("" if none;
// excludes RedactedThinkingBlock).
func (r LlmResponse) Thinking() string {
	var out strings.Builder
	for _, block := range r.Content {
		switch b := block.(type) {
		case ThinkingBlock:
			out.WriteString(b.Text)
		case TextBlock, ImageBlock, DocumentBlock, ToolUseBlock, ToolResultBlock, RedactedThinkingBlock, ProviderToolBlock:
		}
	}
	return out.String()
}

// ToolUses returns all ToolUseBlock entries in wire order.
func (r LlmResponse) ToolUses() []ToolUseBlock {
	out := []ToolUseBlock{}
	for _, block := range r.Content {
		switch b := block.(type) {
		case ToolUseBlock:
			out = append(out, b)
		case TextBlock, ImageBlock, DocumentBlock, ToolResultBlock, ThinkingBlock, RedactedThinkingBlock, ProviderToolBlock:
		}
	}
	return out
}

// ContainerID is the id of the container the provider ran code in, from the last block that names one,
// nil for none. Set it as CodeExecutionTool.Container to go on with the same files.
func (r LlmResponse) ContainerID() *string {
	for _, block := range slices.Backward(r.Content) {
		tool, ok := block.(ProviderToolBlock)
		if !ok {
			continue
		}
		named, key := map[string]any(nil), ""
		switch tool.Provider {
		case ProviderKindAnthropic:
			named, _ = jsonMap(tool.Data, "container")
			key = "id"
		case ProviderKindOpenAI:
			named, key = tool.Data, "container_id"
		case ProviderKindGemini, ProviderKindOpenRouter, ProviderKindOpenAICompatible, ProviderKindSystemOne:
		}
		if id, ok := jsonString(named, key); ok {
			return &id
		}
	}
	return nil
}

// ToAssistantMessage copies r.Content verbatim into an assistant Message, preserving
// ThinkingBlock signatures/encrypted payloads, RedactedThinkingBlock, and ToolUseBlock signatures.
func (r LlmResponse) ToAssistantMessage() Message {
	content := make([]ContentBlock, len(r.Content))
	copy(content, r.Content)
	return Message{
		Role:    RoleAssistant,
		Content: content,
	}
}

// finalText is the text of the final answer: without what a model wrote between the calls of a provider's
// tools before it (spec §4.3).
func (r LlmResponse) finalText() string {
	var out strings.Builder
	afterTool := false
	for _, block := range r.Content {
		switch b := block.(type) {
		case TextBlock:
			if b.Phase != nil && *b.Phase == "commentary" {
				continue
			}
			if afterTool {
				out.Reset()
				afterTool = false
			}
			out.WriteString(b.Text)
		case ProviderToolBlock:
			afterTool = true
		case ImageBlock, DocumentBlock, ToolUseBlock, ToolResultBlock, ThinkingBlock, RedactedThinkingBlock:
		}
	}
	return out.String()
}

// DecodeJSON strictly decodes the text of the final answer into dst with json.Unmarshal (no markdown-fence stripping).
// Fails closed with ErrKindParse on empty, fenced, or malformed JSON, and on an answer that ended as
// FinishReasonMalformedOutput, whatever its text is.
func (r LlmResponse) DecodeJSON(dst any) error {
	if _, malformed := r.FinishReason.(FinishReasonMalformedOutput); malformed {
		return NewParseError("the provider says that the output is malformed")
	}
	text := r.finalText()
	if !rawJSONWellFormed([]byte(text)) {
		return NewParseError("response text is not valid JSON: a string holds a lone surrogate")
	}
	if err := json.Unmarshal([]byte(text), dst); err != nil {
		return NewParseError(fmt.Sprintf("response text is not valid JSON: %v", err))
	}
	return nil
}

func (r LlmResponse) MarshalJSON() ([]byte, error) {
	content := r.Content
	if content == nil {
		content = []ContentBlock{}
	}
	return json.Marshal(struct {
		Content       []ContentBlock `json:"content"`
		FinishReason  FinishReason   `json:"finish_reason"`
		Usage         *TokenUsage    `json:"usage,omitempty"`
		ModelID       string         `json:"model_id"`
		ServiceTier   *string        `json:"service_tier,omitempty"`
		UpstreamRoute *UpstreamRoute `json:"upstream_route,omitempty"`
	}{
		Content:       content,
		FinishReason:  r.FinishReason,
		Usage:         r.Usage,
		ModelID:       r.ModelID,
		ServiceTier:   r.ServiceTier,
		UpstreamRoute: r.UpstreamRoute,
	})
}

// UnmarshalJSON strictly decodes the JSON form; a refusal is a configuration error (spec §1.5).
func (r *LlmResponse) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("LlmResponse", &err)
	raw, err := decodeStrictObject(data, allowedKeys(
		"content",
		"finish_reason",
		"usage",
		"model_id",
		"service_tier",
		"upstream_route",
	))
	if err != nil {
		return err
	}
	contentRaw, ok := raw["content"]
	if !ok || isJSONNull(contentRaw) {
		return fmt.Errorf("response missing required field \"content\"")
	}
	var rawBlocks []json.RawMessage
	if err := json.Unmarshal(contentRaw, &rawBlocks); err != nil {
		return err
	}
	if rawBlocks == nil {
		return fmt.Errorf("response content must be an array")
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
	usage, err := decodeOptional[TokenUsage](raw, "usage")
	if err != nil {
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
	serviceTier, err := decodeOptionalString(raw, "service_tier")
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
		ServiceTier:   serviceTier,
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
	Capabilities       ChatCapabilitySet
	SupportedReasoning []ReasoningEffort
}

// MarshalJSON writes the JSON form.
func (m ModelSpec) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Provider           string            `json:"provider"`
		ID                 string            `json:"id"`
		Aliases            []string          `json:"aliases"`
		DisplayName        *string           `json:"display_name,omitempty"`
		ContextWindow      uint64            `json:"context_window"`
		MaxOutput          uint64            `json:"max_output"`
		Capabilities       ChatCapabilitySet `json:"capabilities"`
		SupportedReasoning []ReasoningEffort `json:"supported_reasoning"`
	}{
		Provider: m.Provider, ID: m.ID, Aliases: listOrEmpty(m.Aliases), DisplayName: m.DisplayName,
		ContextWindow: m.ContextWindow, MaxOutput: m.MaxOutput, Capabilities: m.Capabilities,
		SupportedReasoning: listOrEmpty(m.SupportedReasoning),
	})
}

// UnmarshalJSON strictly decodes the JSON form; a refusal is a configuration error (spec §1.5).
func (m *ModelSpec) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("ModelSpec", &err)
	raw, err := decodeStrictObject(data, allowedKeys("provider", "id", "aliases", "display_name", "context_window",
		"max_output", "capabilities", "supported_reasoning"))
	if err != nil {
		return err
	}
	var out ModelSpec
	if out.Provider, err = decodeRequired[string](raw, "provider"); err != nil {
		return err
	}
	if out.ID, err = decodeRequired[string](raw, "id"); err != nil {
		return err
	}
	if out.Aliases, err = decodeStringsOrEmpty(raw, "aliases"); err != nil {
		return err
	}
	if out.DisplayName, err = decodeOptionalString(raw, "display_name"); err != nil {
		return err
	}
	if out.ContextWindow, err = decodeInteger(raw, "context_window"); err != nil {
		return err
	}
	if out.MaxOutput, err = decodeInteger(raw, "max_output"); err != nil {
		return err
	}
	if out.Capabilities, err = decodeRequired[ChatCapabilitySet](raw, "capabilities"); err != nil {
		return err
	}
	if out.SupportedReasoning, err = decodeListOrEmpty[ReasoningEffort](raw, "supported_reasoning"); err != nil {
		return err
	}
	*m = out
	return nil
}

// ModelInfo is one model as its provider publishes it in the model list (spec §2.5). A nil field
// means the provider does not publish the fact, never that the model lacks it.
// An empty, non-nil slice is a published fact: the provider lists none.
type ModelInfo struct {
	ID            string  `json:"id"`
	DisplayName   *string `json:"display_name,omitempty"`
	ContextWindow *uint64 `json:"context_window,omitempty"`
	MaxOutput     *uint64 `json:"max_output,omitempty"`
	// InputModalities names the kinds of data the model takes: "text", "image", "audio", "video",
	// "document", or the provider's own name for anything else.
	InputModalities []string `json:"input_modalities,omitzero"`
	// OutputModalities names the kinds of data the model gives, as InputModalities does.
	OutputModalities []string `json:"output_modalities,omitzero"`
	// ReasoningEfforts holds the published levels that LlmRequest.Reasoning can set on this model.
	ReasoningEfforts  []ReasoningEffort `json:"reasoning_efforts,omitzero"`
	ToolUse           *bool             `json:"tool_use,omitempty"`
	StructuredOutputs *bool             `json:"structured_outputs,omitempty"`
	// WebSearch is whether the model can use the provider's web search.
	WebSearch *bool `json:"web_search,omitempty"`
	// CodeExecution is whether the model can use the provider's code execution.
	CodeExecution *bool `json:"code_execution,omitempty"`
}

// UnmarshalJSON strictly decodes the JSON form; a refusal is a configuration error (spec §1.5).
func (m *ModelInfo) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("ModelInfo", &err)
	raw, err := decodeStrictObject(data, allowedKeys("id", "display_name", "context_window", "max_output",
		"input_modalities", "output_modalities", "reasoning_efforts", "tool_use", "structured_outputs", "web_search",
		"code_execution"))
	if err != nil {
		return err
	}
	var out ModelInfo
	if out.ID, err = decodeRequired[string](raw, "id"); err != nil {
		return err
	}
	if out.DisplayName, err = decodeOptionalString(raw, "display_name"); err != nil {
		return err
	}
	for key, target := range map[string]**uint64{"context_window": &out.ContextWindow, "max_output": &out.MaxOutput} {
		if *target, err = decodeOptionalInteger(raw, key); err != nil {
			return err
		}
	}
	for key, target := range map[string]*[]string{
		"input_modalities": &out.InputModalities, "output_modalities": &out.OutputModalities,
	} {
		if *target, err = decodeOptionalStrings(raw, key); err != nil {
			return err
		}
	}
	efforts, err := decodeOptional[[]ReasoningEffort](raw, "reasoning_efforts")
	if err != nil {
		return err
	}
	if efforts != nil {
		out.ReasoningEfforts = *efforts
	}
	for key, target := range map[string]**bool{
		"tool_use": &out.ToolUse, "structured_outputs": &out.StructuredOutputs, "web_search": &out.WebSearch,
		"code_execution": &out.CodeExecution,
	} {
		if *target, err = decodeOptional[bool](raw, key); err != nil {
			return err
		}
	}
	*m = out
	return nil
}

// StreamingChunk is a closed sum type (17 variants) sealed by an unexported marker method.
type StreamingChunk interface {
	isStreamingChunk()
	StreamingChunkKind() string
}

type TextDeltaChunk struct {
	Text string
	// Phase is the phase of the text block.
	Phase *string
}

// TextSignatureChunk is the opaque signature of the current text block, which closes it (Gemini).
type TextSignatureChunk struct {
	Signature string
}

// TextStopChunk closes the current text block; sent only when another one follows directly.
type TextStopChunk struct{}

// CitationChunk is a source of the current text block, or of the last one when none is open.
type CitationChunk struct {
	Citation Citation
}

// ProviderToolChunk is a whole ProviderToolBlock.
type ProviderToolChunk struct {
	Provider ProviderKind
	Data     map[string]any
}
type ThinkingDeltaChunk struct {
	Text string
}
type ThinkingSignatureChunk struct {
	Provider  ProviderKind
	Signature string
}
type ThinkingEncryptedChunk struct {
	Provider  ProviderKind
	Encrypted string
}

// ThinkingStopChunk closes the current reasoning block; sent only when another one follows directly.
type ThinkingStopChunk struct{}

type RedactedThinkingChunk struct {
	Data string
}
type ToolUseStartChunk struct {
	ID   string
	Name string
	// Toolset marks a call that belongs to the provider's computer use; nil for any other call.
	Toolset *string
	// Namespace is OpenAI's namespace of a call to a tool that tool search loaded; nil for any
	// other call.
	Namespace *string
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
	ServiceTier  *string
}
type ModelIDChunk struct {
	Model string
}
type UpstreamRouteChunk struct {
	Route UpstreamRoute
}

func (TextDeltaChunk) isStreamingChunk()         { /* seals the StreamingChunk union */ }
func (TextSignatureChunk) isStreamingChunk()     { /* seals the StreamingChunk union */ }
func (TextStopChunk) isStreamingChunk()          { /* seals the StreamingChunk union */ }
func (CitationChunk) isStreamingChunk()          { /* seals the StreamingChunk union */ }
func (ProviderToolChunk) isStreamingChunk()      { /* seals the StreamingChunk union */ }
func (ThinkingDeltaChunk) isStreamingChunk()     { /* seals the StreamingChunk union */ }
func (ThinkingSignatureChunk) isStreamingChunk() { /* seals the StreamingChunk union */ }
func (ThinkingEncryptedChunk) isStreamingChunk() { /* seals the StreamingChunk union */ }
func (ThinkingStopChunk) isStreamingChunk()      { /* seals the StreamingChunk union */ }
func (RedactedThinkingChunk) isStreamingChunk()  { /* seals the StreamingChunk union */ }
func (ToolUseStartChunk) isStreamingChunk()      { /* seals the StreamingChunk union */ }
func (ToolUseDeltaChunk) isStreamingChunk()      { /* seals the StreamingChunk union */ }
func (ToolUseSignatureChunk) isStreamingChunk()  { /* seals the StreamingChunk union */ }
func (ToolUseStopChunk) isStreamingChunk()       { /* seals the StreamingChunk union */ }
func (MessageDeltaChunk) isStreamingChunk()      { /* seals the StreamingChunk union */ }
func (ModelIDChunk) isStreamingChunk()           { /* seals the StreamingChunk union */ }
func (UpstreamRouteChunk) isStreamingChunk()     { /* seals the StreamingChunk union */ }

func (TextDeltaChunk) StreamingChunkKind() string         { return "text_delta" }
func (TextSignatureChunk) StreamingChunkKind() string     { return "text_signature" }
func (TextStopChunk) StreamingChunkKind() string          { return "text_stop" }
func (CitationChunk) StreamingChunkKind() string          { return "citation" }
func (ProviderToolChunk) StreamingChunkKind() string      { return "provider_tool" }
func (ThinkingDeltaChunk) StreamingChunkKind() string     { return "thinking_delta" }
func (ThinkingSignatureChunk) StreamingChunkKind() string { return "thinking_signature" }
func (ThinkingEncryptedChunk) StreamingChunkKind() string { return "thinking_encrypted" }
func (ThinkingStopChunk) StreamingChunkKind() string      { return "thinking_stop" }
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
		Kind  string  `json:"kind"`
		Text  string  `json:"text"`
		Phase *string `json:"phase,omitempty"`
	}{Kind: "text_delta", Text: c.Text, Phase: c.Phase})
}

func (c TextSignatureChunk) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind      string `json:"kind"`
		Signature string `json:"signature"`
	}{Kind: "text_signature", Signature: c.Signature})
}

func (TextStopChunk) MarshalJSON() ([]byte, error) { return []byte(`{"kind":"text_stop"}`), nil }
func (ThinkingStopChunk) MarshalJSON() ([]byte, error) {
	return []byte(`{"kind":"thinking_stop"}`), nil
}

func (c CitationChunk) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind     string   `json:"kind"`
		Citation Citation `json:"citation"`
	}{Kind: "citation", Citation: c.Citation})
}

func (c ProviderToolChunk) MarshalJSON() ([]byte, error) {
	return marshalProviderToolData(c.Provider, c.Data)
}

func (c ThinkingDeltaChunk) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind string `json:"kind"`
		Text string `json:"text"`
	}{Kind: "thinking_delta", Text: c.Text})
}

func (c ThinkingSignatureChunk) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind      string       `json:"kind"`
		Provider  ProviderKind `json:"provider"`
		Signature string       `json:"signature"`
	}{Kind: "thinking_signature", Provider: c.Provider, Signature: c.Signature})
}

func (c ThinkingEncryptedChunk) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind      string       `json:"kind"`
		Provider  ProviderKind `json:"provider"`
		Encrypted string       `json:"encrypted"`
	}{Kind: "thinking_encrypted", Provider: c.Provider, Encrypted: c.Encrypted})
}

func (c RedactedThinkingChunk) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind string `json:"kind"`
		Data string `json:"data"`
	}{Kind: "redacted_thinking", Data: c.Data})
}

func (c ToolUseStartChunk) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind      string  `json:"kind"`
		ID        string  `json:"id"`
		Name      string  `json:"name"`
		Toolset   *string `json:"toolset,omitempty"`
		Namespace *string `json:"namespace,omitempty"`
	}{Kind: "tool_use_start", ID: c.ID, Name: c.Name, Toolset: c.Toolset, Namespace: c.Namespace})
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
		ServiceTier  *string      `json:"service_tier,omitempty"`
	}{Kind: "message_delta", FinishReason: c.FinishReason, Usage: c.Usage, ServiceTier: c.ServiceTier})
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

// UnmarshalStreamingChunk strictly decodes any StreamingChunk variant; a refusal is a configuration error (spec §1.5).
func UnmarshalStreamingChunk(data []byte) (chunk StreamingChunk, err error) {
	defer refuseAsConfiguration("StreamingChunk", &err)
	kind, raw, err := decodeTaggedObject(data)
	if err != nil {
		return nil, err
	}
	switch kind {
	case "text_delta":
		phase, err := decodeOptional[string](raw, "phase")
		if err != nil {
			return nil, err
		}
		delete(raw, "phase")
		s, err := decodeChunkString(raw, kind, "text")
		if err != nil {
			return nil, err
		}
		return TextDeltaChunk{Text: s, Phase: phase}, nil
	case "text_signature":
		s, err := decodeChunkString(raw, kind, "signature")
		if err != nil {
			return nil, err
		}
		return TextSignatureChunk{Signature: s}, nil
	case "text_stop":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return TextStopChunk{}, nil
	case "thinking_stop":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return ThinkingStopChunk{}, nil
	case "citation":
		if err := checkAllowedKeys(raw, allowedKeys("kind", "citation")); err != nil {
			return nil, err
		}
		v, ok := raw["citation"]
		if !ok {
			return nil, fmt.Errorf("citation missing \"citation\"")
		}
		var citation Citation
		if err := json.Unmarshal(v, &citation); err != nil {
			return nil, err
		}
		return CitationChunk{Citation: citation}, nil
	case "provider_tool":
		provider, data, err := decodeProviderToolData(raw)
		if err != nil {
			return nil, err
		}
		return ProviderToolChunk{Provider: provider, Data: data}, nil
	case "thinking_delta":
		s, err := decodeChunkString(raw, kind, "text")
		if err != nil {
			return nil, err
		}
		return ThinkingDeltaChunk{Text: s}, nil
	case "thinking_signature":
		provider, s, err := decodeProviderChunkString(raw, kind, "signature")
		if err != nil {
			return nil, err
		}
		return ThinkingSignatureChunk{Provider: provider, Signature: s}, nil
	case "thinking_encrypted":
		provider, s, err := decodeProviderChunkString(raw, kind, "encrypted")
		if err != nil {
			return nil, err
		}
		return ThinkingEncryptedChunk{Provider: provider, Encrypted: s}, nil
	case "redacted_thinking":
		s, err := decodeChunkString(raw, kind, "data")
		if err != nil {
			return nil, err
		}
		return RedactedThinkingChunk{Data: s}, nil
	case "tool_use_start":
		if err := checkAllowedKeys(raw, allowedKeys("kind", "id", "name", "toolset", "namespace")); err != nil {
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
		toolset, err := decodeOptional[string](raw, "toolset")
		if err != nil {
			return nil, err
		}
		namespace, err := decodeOptionalString(raw, "namespace")
		if err != nil {
			return nil, err
		}
		return ToolUseStartChunk{ID: id, Name: name, Toolset: toolset, Namespace: namespace}, nil
	case "tool_use_delta":
		s, err := decodeChunkString(raw, kind, "partial_args")
		if err != nil {
			return nil, err
		}
		return ToolUseDeltaChunk{PartialArgs: s}, nil
	case "tool_use_signature":
		s, err := decodeChunkString(raw, kind, "signature")
		if err != nil {
			return nil, err
		}
		return ToolUseSignatureChunk{Signature: s}, nil
	case "tool_use_stop":
		if err := checkAllowedKeys(raw, allowedKeys("kind")); err != nil {
			return nil, err
		}
		return ToolUseStopChunk{}, nil
	case "message_delta":
		return unmarshalMessageDeltaChunk(raw)
	case "model_id":
		s, err := decodeChunkString(raw, kind, "model")
		if err != nil {
			return nil, err
		}
		return ModelIDChunk{Model: s}, nil
	case "upstream_route":
		if err := checkAllowedKeys(raw, allowedKeys("kind", "route")); err != nil {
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
		return nil, fmt.Errorf("unknown streaming chunk kind %q", kind)
	}
}

// decodeChunkString decodes a chunk whose one field besides kind is the string field.
func decodeChunkString(raw map[string]json.RawMessage, kind, field string) (string, error) {
	if err := checkAllowedKeys(raw, allowedKeys("kind", field)); err != nil {
		return "", err
	}
	v, ok := raw[field]
	if !ok {
		return "", fmt.Errorf("%s missing %q", kind, field)
	}
	return decodeExactString(v)
}

// decodeProviderChunkString decodes a chunk that has a provider and one string field besides kind.
func decodeProviderChunkString(raw map[string]json.RawMessage, kind, field string) (ProviderKind, string, error) {
	v, ok := raw["provider"]
	if !ok {
		return "", "", fmt.Errorf("%s missing \"provider\"", kind)
	}
	var provider ProviderKind
	if err := json.Unmarshal(v, &provider); err != nil {
		return "", "", err
	}
	delete(raw, "provider")
	s, err := decodeChunkString(raw, kind, field)
	return provider, s, err
}

// unmarshalMessageDeltaChunk decodes the fields of a message_delta chunk: a finish reason and usage,
// each optional.
func unmarshalMessageDeltaChunk(raw map[string]json.RawMessage) (StreamingChunk, error) {
	if err := checkAllowedKeys(raw, allowedKeys("kind", "finish_reason", "usage", "service_tier")); err != nil {
		return nil, err
	}
	var fr FinishReason
	if v, ok := raw["finish_reason"]; ok && !isJSONNull(v) {
		var err error
		if fr, err = UnmarshalFinishReason(v); err != nil {
			return nil, err
		}
	}
	var usage *TokenUsage
	if v, ok := raw["usage"]; ok && !isJSONNull(v) {
		var u TokenUsage
		if err := json.Unmarshal(v, &u); err != nil {
			return nil, err
		}
		usage = &u
	}
	serviceTier, err := decodeOptionalString(raw, "service_tier")
	if err != nil {
		return nil, err
	}
	return MessageDeltaChunk{FinishReason: fr, Usage: usage, ServiceTier: serviceTier}, nil
}
