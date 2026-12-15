package llmclient

import (
	"bytes"
	"crypto/rand"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"time"
)

// CreateProvider constructs the concrete LlmProvider for any validated ProviderProfile and optional
// ProviderCredential, failing closed on incompatible credential kinds.
func CreateProvider(
	profile *ProviderProfile,
	cred *ProviderCredential,
	options ClientOptions,
) (LlmProvider, error) {
	if profile == nil {
		return nil, NewConfigurationError("profile must not be nil")
	}
	switch profile.Kind() {
	case ProviderKindOpenAI:
		return NewOpenAIResponsesProvider(profile, cred, options)
	case ProviderKindOpenAICompatible:
		return NewOpenAICompatibleProvider(profile, cred, options)
	case ProviderKindOpenRouter:
		return NewOpenRouterProvider(profile, cred, options)
	case ProviderKindGemini:
		return NewGeminiProvider(profile, cred, options)
	case ProviderKindAnthropic:
		return NewAnthropicProvider(profile, cred, options)
	}
	return nil, NewConfigurationError(fmt.Sprintf("unsupported provider kind %q", profile.Kind()))
}

// extractSingleSystemText extracts at most one text-only RoleSystem message (spec §7).
func extractSingleSystemText(messages []Message) (*string, error) {
	var found *string
	for _, msg := range messages {
		if msg.Role != RoleSystem {
			continue
		}
		if found != nil {
			return nil, NewInternalError("at most one system message is allowed")
		}
		var buf strings.Builder
		for _, block := range msg.Content {
			switch b := block.(type) {
			case TextBlock:
				buf.WriteString(b.Text)
				continue
			case ToolUseBlock, ToolResultBlock, ThinkingBlock, RedactedThinkingBlock:
				return nil, NewInternalError("system message may contain only text content blocks")
			}
			return nil, NewInternalError(fmt.Sprintf("unreachable content block %T", block))
		}
		s := buf.String()
		found = &s
	}
	return found, nil
}

func formatProviderSummary(profile *ProviderProfile, kind ProviderKind, authMode ProviderAuthMode) string {
	id := "<nil>"
	if profile != nil {
		id = profile.ID()
	}
	return fmt.Sprintf("<provider id=%s kind=%s auth_mode=%s>", id, kind, authMode)
}

// encodePathSegment percent-encodes a single URL path segment per RFC 3986 unreserved characters
// so caller-controlled model/deployment names cannot inject path traversal or query delimiters.
func encodePathSegment(segment string) string {
	if segment == "." {
		return "%2E"
	}
	if segment == ".." {
		return "%2E%2E"
	}
	var out strings.Builder
	out.Grow(len(segment))
	for i := 0; i < len(segment); i++ {
		b := segment[i]
		if (b >= 'a' && b <= 'z') ||
			(b >= 'A' && b <= 'Z') ||
			(b >= '0' && b <= '9') ||
			b == '-' || b == '.' || b == '_' || b == '~' {
			out.WriteByte(b)
		} else {
			fmt.Fprintf(&out, "%%%02X", b)
		}
	}
	return out.String()
}

// parseOpenAIError classifies OpenAI-family { error: { code, type, message } } error bodies.
// Returns (providerErr, "", true) if deterministically classified (e.g. context_exceeded),
// or (nil, formattedMessage, false) to defer to classifyGenericStatus.
func parseOpenAIError(status int, body []byte, model string) (*LlmProviderError, string, bool) {
	raw := string(body)
	val, err := decodeJSONMap(body)
	if err != nil {
		return nil, raw, false
	}
	errObj, _ := val["error"].(map[string]any)
	code, _ := errObj["code"].(string)
	ty, _ := errObj["type"].(string)
	msg, hasMsg := errObj["message"].(string)
	if !hasMsg {
		msg = raw
	}

	if status == 400 {
		lower := strings.ToLower(msg)
		isOverflow := code == "context_length_exceeded" ||
			ty == "exceed_context_size_error" ||
			(code == "" && ty == "" &&
				(strings.Contains(lower, "exceeds the available context size") ||
					strings.Contains(lower, "maximum context length") ||
					strings.Contains(lower, "context window") ||
					strings.Contains(lower, "n_ctx")))
		if isOverflow {
			return NewContextExceededError(model, nil, nil), "", true
		}
	}

	if code != "" {
		return nil, fmt.Sprintf("%s: %s", code, msg), false
	}
	return nil, msg, false
}

func marshalJSONNoEscape(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	b := buf.Bytes()
	if len(b) > 0 && b[len(b)-1] == '\n' {
		b = b[:len(b)-1]
	}
	return b, nil
}

func decodeJSONMap(data []byte) (map[string]any, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	var m map[string]any
	if err := dec.Decode(&m); err != nil {
		return nil, err
	}
	if m == nil {
		return nil, fmt.Errorf("expected JSON object")
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		return nil, fmt.Errorf("unexpected trailing JSON content")
	}
	return m, nil
}

func jsonString(m map[string]any, key string) (string, bool) {
	if m == nil {
		return "", false
	}
	v, ok := m[key]
	if !ok || v == nil {
		return "", false
	}
	s, ok := v.(string)
	return s, ok
}

func jsonMap(m map[string]any, key string) (map[string]any, bool) {
	if m == nil {
		return nil, false
	}
	v, ok := m[key]
	if !ok || v == nil {
		return nil, false
	}
	sub, ok := v.(map[string]any)
	return sub, ok
}

func jsonSlice(m map[string]any, key string) ([]any, bool) {
	if m == nil {
		return nil, false
	}
	v, ok := m[key]
	if !ok || v == nil {
		return nil, false
	}
	s, ok := v.([]any)
	return s, ok
}

func jsonBool(m map[string]any, key string) (bool, bool) {
	if m == nil {
		return false, false
	}
	v, ok := m[key]
	if !ok || v == nil {
		return false, false
	}
	b, ok := v.(bool)
	return b, ok
}

func jsonUint64(m map[string]any, key string) (uint64, bool) {
	if m == nil {
		return 0, false
	}
	v, ok := m[key]
	if !ok || v == nil {
		return 0, false
	}
	return asNonNegInt(v)
}

func saturatingAddUint64(a, b uint64) uint64 {
	sum := a + b
	if sum < a {
		return ^uint64(0)
	}
	return sum
}

// mintUUIDv7 generates an RFC 9562 UUIDv7 string using stdlib crypto/rand.
func mintUUIDv7() string {
	var b [16]byte
	ms := uint64(time.Now().UnixMilli())
	b[0] = byte(ms >> 40)
	b[1] = byte(ms >> 32)
	b[2] = byte(ms >> 24)
	b[3] = byte(ms >> 16)
	b[4] = byte(ms >> 8)
	b[5] = byte(ms)
	_, _ = rand.Read(b[6:])
	b[6] = (b[6] & 0x0f) | 0x70 // version 7
	b[8] = (b[8] & 0x3f) | 0x80 // RFC 4122/9562 variant
	return fmt.Sprintf("%08x-%04x-%04x-%04x-%012x",
		binary.BigEndian.Uint32(b[0:4]),
		binary.BigEndian.Uint16(b[4:6]),
		binary.BigEndian.Uint16(b[6:8]),
		binary.BigEndian.Uint16(b[8:10]),
		b[10:16],
	)
}

func isValidUUID(s string) bool {
	if len(s) != 36 {
		return false
	}
	for i := 0; i < 36; i++ {
		c := s[i]
		if i == 8 || i == 13 || i == 18 || i == 23 {
			if c != '-' {
				return false
			}
			continue
		}
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')) {
			return false
		}
	}
	return true
}
