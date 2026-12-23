package llmclient

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync"
	"unicode/utf16"
)

const maxSafeJCSInt = 9_007_199_254_740_991

// JcsCanonicalize serializes any JSON-compatible value according to RFC 8785 (JCS):
// UTF-16 code-unit key order, ECMAScript Number::toString formatting, and unescaped non-HTML UTF-8.
func JcsCanonicalize(value any) (string, error) {
	var buf strings.Builder
	if err := writeJCS(value, &buf); err != nil {
		return "", err
	}
	return buf.String(), nil
}

func writeJCS(value any, out *strings.Builder) error {
	switch v := value.(type) {
	case nil:
		out.WriteString("null")
		return nil
	case bool:
		out.WriteString(strconv.FormatBool(v))
		return nil
	case int:
		return writeJCSInt64(int64(v), out)
	case int8:
		return writeJCSInt64(int64(v), out)
	case int16:
		return writeJCSInt64(int64(v), out)
	case int32:
		return writeJCSInt64(int64(v), out)
	case int64:
		return writeJCSInt64(v, out)
	case uint:
		return writeJCSUint64(uint64(v), out)
	case uint8:
		return writeJCSUint64(uint64(v), out)
	case uint16:
		return writeJCSUint64(uint64(v), out)
	case uint32:
		return writeJCSUint64(uint64(v), out)
	case uint64:
		return writeJCSUint64(v, out)
	case float32:
		return writeJCSFloat64(float64(v), out)
	case float64:
		return writeJCSFloat64(v, out)
	case json.Number:
		return writeJCSNumber(v, out)
	case string:
		writeJCSString(v, out)
		return nil
	case []any:
		return writeJCSArray(v, out)
	case map[string]any:
		return writeJCSObject(v, out)
	default:
		// Marshal arbitrary structs/slices via encoding/json then canonicalize decoded value.
		raw, err := json.Marshal(v)
		if err != nil {
			return NewInternalError(fmt.Sprintf("JCS marshal failed: %v", err))
		}
		dec := json.NewDecoder(bytes.NewReader(raw))
		dec.UseNumber()
		var generic any
		if err := dec.Decode(&generic); err != nil {
			return NewInternalError(fmt.Sprintf("JCS decode failed: %v", err))
		}
		return writeJCS(generic, out)
	}
}

// writeJCSNumber writes a decoded JSON number: an integer literal within the safe range keeps its
// exact digits, anything else is formatted as an IEEE 754 double (RFC 8785 §3.2.2.3).
func writeJCSNumber(v json.Number, out *strings.Builder) error {
	s := v.String()
	if !strings.ContainsAny(s, ".eE") {
		if i, err := strconv.ParseInt(s, 10, 64); err == nil && i >= -maxSafeJCSInt && i <= maxSafeJCSInt {
			out.WriteString(strconv.FormatInt(i, 10))
			return nil
		}
		if u, err := strconv.ParseUint(s, 10, 64); err == nil && u <= maxSafeJCSInt {
			out.WriteString(strconv.FormatUint(u, 10))
			return nil
		}
	}
	f, err := v.Float64()
	if err != nil {
		return NewInternalError(fmt.Sprintf("invalid JSON number %q: %v", s, err))
	}
	return writeJCSFloat64(f, out)
}

// writeJCSArray writes an array's elements in their order (RFC 8785 §3.2.1).
func writeJCSArray(v []any, out *strings.Builder) error {
	out.WriteByte('[')
	for i, item := range v {
		if i > 0 {
			out.WriteByte(',')
		}
		if err := writeJCS(item, out); err != nil {
			return err
		}
	}
	out.WriteByte(']')
	return nil
}

// writeJCSObject writes an object's members sorted by the UTF-16 code units of their keys
// (RFC 8785 §3.2.3).
func writeJCSObject(v map[string]any, out *strings.Builder) error {
	keys := make([]string, 0, len(v))
	for k := range v {
		keys = append(keys, k)
	}
	slices.SortFunc(keys, compareUTF16)
	out.WriteByte('{')
	for i, k := range keys {
		if i > 0 {
			out.WriteByte(',')
		}
		writeJCSString(k, out)
		out.WriteByte(':')
		if err := writeJCS(v[k], out); err != nil {
			return err
		}
	}
	out.WriteByte('}')
	return nil
}

func writeJCSInt64(i int64, out *strings.Builder) error {
	if i >= -maxSafeJCSInt && i <= maxSafeJCSInt {
		out.WriteString(strconv.FormatInt(i, 10))
		return nil
	}
	return writeJCSFloat64(float64(i), out)
}

func writeJCSUint64(u uint64, out *strings.Builder) error {
	if u <= maxSafeJCSInt {
		out.WriteString(strconv.FormatUint(u, 10))
		return nil
	}
	return writeJCSFloat64(float64(u), out)
}

// writeJCSFloat64 implements RFC 8785 §3.2.2.3 (ECMAScript Number::toString).
func writeJCSFloat64(val float64, out *strings.Builder) error {
	if math.IsNaN(val) || math.IsInf(val, 0) {
		return NewInternalError("non-finite floating point number not allowed in JCS")
	}
	if val == 0 {
		out.WriteByte('0')
		return nil
	}
	if val < 0 {
		out.WriteByte('-')
		val = -val
	}
	// Shortest round-trip scientific representation via Ryū/Grisu in Go stdlib.
	s := strconv.FormatFloat(val, 'e', -1, 64)
	mant, expStr, ok := strings.Cut(s, "e")
	if !ok {
		out.WriteString(s)
		return nil
	}
	exp, err := strconv.Atoi(expStr)
	if err != nil {
		return NewInternalError(fmt.Sprintf("parse exponent %q: %v", expStr, err))
	}
	digits := strings.ReplaceAll(mant, ".", "")
	if exp >= -6 && exp < 21 {
		writeJCSDecimalNotation(digits, exp, out)
	} else {
		writeJCSExponentNotation(digits, exp, out)
	}
	return nil
}

// writeJCSDecimalNotation writes the significant digits of a positive number whose decimal exponent
// is in [-6, 21) without an exponent: padded with zeros on the right, split by the point, or led by
// "0." and zeros (ECMAScript Number::toString, steps 6 to 8).
func writeJCSDecimalNotation(digits string, exp int, out *strings.Builder) {
	if exp < 0 {
		out.WriteString("0.")
		out.WriteString(strings.Repeat("0", -exp-1))
		out.WriteString(digits)
		return
	}
	intLen := exp + 1
	if intLen >= len(digits) {
		out.WriteString(digits)
		out.WriteString(strings.Repeat("0", intLen-len(digits)))
		return
	}
	out.WriteString(digits[:intLen])
	out.WriteByte('.')
	out.WriteString(digits[intLen:])
}

// writeJCSExponentNotation writes the significant digits of a positive number with one digit before
// the point and a signed exponent, as in 1e+21 or 1.5e-7 (ECMAScript Number::toString, steps 9 and 10).
func writeJCSExponentNotation(digits string, exp int, out *strings.Builder) {
	out.WriteByte(digits[0])
	if len(digits) > 1 {
		out.WriteByte('.')
		out.WriteString(digits[1:])
	}
	out.WriteByte('e')
	if exp >= 0 {
		out.WriteByte('+')
	}
	out.WriteString(strconv.Itoa(exp))
}

// writeJCSString serializes a JSON string per RFC 8785 §3.2.2.2 without HTML escaping.
func writeJCSString(s string, out *strings.Builder) {
	out.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			out.WriteString(`\"`)
		case '\\':
			out.WriteString(`\\`)
		case '\b':
			out.WriteString(`\b`)
		case '\f':
			out.WriteString(`\f`)
		case '\n':
			out.WriteString(`\n`)
		case '\r':
			out.WriteString(`\r`)
		case '\t':
			out.WriteString(`\t`)
		default:
			if r >= 0 && r < 0x20 {
				fmt.Fprintf(out, `\u%04x`, r)
			} else {
				out.WriteRune(r)
			}
		}
	}
	out.WriteByte('"')
}

// compareUTF16 compares two strings lexicographically by UTF-16 code units (RFC 8785 §3.2.3).
func compareUTF16(a, b string) int {
	ua := utf16.Encode([]rune(a))
	ub := utf16.Encode([]rune(b))
	n := min(len(ua), len(ub))
	for i := 0; i < n; i++ {
		if ua[i] < ub[i] {
			return -1
		}
		if ua[i] > ub[i] {
			return 1
		}
	}
	if len(ua) < len(ub) {
		return -1
	}
	if len(ua) > len(ub) {
		return 1
	}
	return 0
}

// RequestDigest computes the deterministic cross-language RFC 8785 (JCS) SHA-256 request digest.
func RequestDigest(req LlmRequest) (string, error) {
	// RFC 8785 takes I-JSON, whose text is well-formed.
	if !wellFormedText(reflect.ValueOf(req), map[visit]bool{}) {
		return "", NewInternalError("request text is not well-formed Unicode")
	}
	raw, err := json.Marshal(req)
	if err != nil {
		// RFC 8785 has no form of a number that is not finite.
		var refused *json.UnsupportedValueError
		if errors.As(err, &refused) && refused.Value.CanFloat() {
			return "", NewInternalError("non-finite floating point number not allowed in JCS")
		}
		return "", encodeError("request", err)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var val any
	if err := dec.Decode(&val); err != nil {
		return "", NewInternalError(fmt.Sprintf("decode request failed: %v", err))
	}
	canonical, err := JcsCanonicalize(val)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256([]byte(canonical))
	return hex.EncodeToString(sum[:]), nil
}

// CassetteEntry records one request digest and its corresponding LlmResponse.
type CassetteEntry struct {
	RequestDigest string      `json:"request_digest"`
	Response      LlmResponse `json:"response"`
}

func (e *CassetteEntry) UnmarshalJSON(data []byte) error {
	raw, err := decodeStrictObject(data, allowedKeys("request_digest", "response"))
	if err != nil {
		return err
	}
	digestRaw, ok := raw["request_digest"]
	if !ok {
		return fmt.Errorf("cassette entry missing required field \"request_digest\"")
	}
	digest, err := decodeExactString(digestRaw)
	if err != nil {
		return err
	}
	respRaw, ok := raw["response"]
	if !ok || isJSONNull(respRaw) {
		return fmt.Errorf("cassette entry missing required field \"response\"")
	}
	var resp LlmResponse
	if err := json.Unmarshal(respRaw, &resp); err != nil {
		return err
	}
	*e = CassetteEntry{
		RequestDigest: digest,
		Response:      resp,
	}
	return nil
}

// LlmCassette is the cross-language VCR cassette format (spec §6.4).
type LlmCassette struct {
	Scenario     string            `json:"scenario"`
	Capabilities ChatCapabilitySet `json:"capabilities"`
	Entries      []CassetteEntry   `json:"entries"`
}

// UnmarshalJSON strictly decodes the JSON form; a refusal is a configuration error (spec §1.5).
func (c *LlmCassette) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("LlmCassette", &err)
	raw, err := decodeStrictObject(data, allowedKeys("scenario", "capabilities", "entries"))
	if err != nil {
		return err
	}
	scenarioRaw, ok := raw["scenario"]
	if !ok {
		return fmt.Errorf("cassette missing required field \"scenario\"")
	}
	scenario, err := decodeExactString(scenarioRaw)
	if err != nil {
		return err
	}
	capsRaw, ok := raw["capabilities"]
	if !ok {
		return fmt.Errorf("cassette missing required field \"capabilities\"")
	}
	var caps ChatCapabilitySet
	if err := json.Unmarshal(capsRaw, &caps); err != nil {
		return err
	}
	entriesRaw, ok := raw["entries"]
	if !ok || isJSONNull(entriesRaw) {
		return fmt.Errorf("cassette missing required field \"entries\"")
	}
	var rawEntries []json.RawMessage
	if err := json.Unmarshal(entriesRaw, &rawEntries); err != nil {
		return err
	}
	if rawEntries == nil {
		return fmt.Errorf("cassette entries must be an array")
	}
	entries := make([]CassetteEntry, 0, len(rawEntries))
	for _, re := range rawEntries {
		var entry CassetteEntry
		if err := json.Unmarshal(re, &entry); err != nil {
			return err
		}
		entries = append(entries, entry)
	}
	*c = LlmCassette{
		Scenario:     scenario,
		Capabilities: caps,
		Entries:      entries,
	}
	return nil
}

// RecordingProvider wraps a Provider and records the successful unary Dispatch responses of its chat as cassette
// entries (spec §6.4). It gives out what the inner provider gives out; only the chat's calls are recorded.
type RecordingProvider struct {
	inner Provider
	chat  *recordingChat // nil when the inner provider has no chat
}

// recordingChat is what RecordingProvider.Chat gives out: the inner chat, whose unary responses it records.
type recordingChat struct {
	inner   Chat
	mu      sync.Mutex
	entries []CassetteEntry
}

func NewRecordingProvider(inner Provider) *RecordingProvider {
	p := &RecordingProvider{inner: inner}
	if chat, ok := inner.Chat(); ok {
		p.chat = &recordingChat{inner: chat, entries: []CassetteEntry{}}
	}
	return p
}

// IntoCassette returns the entries recorded so far, with the inner chat's capabilities; none without a chat.
func (p *RecordingProvider) IntoCassette(scenario string) LlmCassette {
	if p.chat == nil {
		return LlmCassette{Scenario: scenario, Capabilities: NewChatCapabilitySet(), Entries: []CassetteEntry{}}
	}
	p.chat.mu.Lock()
	defer p.chat.mu.Unlock()
	copied := make([]CassetteEntry, len(p.chat.entries))
	for i, entry := range p.chat.entries {
		copied[i] = CassetteEntry{RequestDigest: entry.RequestDigest, Response: cloneResponse(entry.Response)}
	}
	return LlmCassette{
		Scenario:     scenario,
		Capabilities: p.chat.inner.Capabilities(),
		Entries:      copied,
	}
}

func (p *RecordingProvider) Name() string               { return p.inner.Name() }
func (p *RecordingProvider) Kind() ProviderKind         { return p.inner.Kind() }
func (p *RecordingProvider) AuthMode() ProviderAuthMode { return p.inner.AuthMode() }

func (p *RecordingProvider) ListModels(ctx context.Context) ([]ModelInfo, error) {
	return p.inner.ListModels(ctx)
}

// Chat returns the inner provider's chat, whose unary responses are recorded.
func (p *RecordingProvider) Chat() (Chat, bool) {
	if p.chat == nil {
		return nil, false
	}
	return p.chat, true
}

// Embedder returns the inner provider's; its calls are not recorded.
func (p *RecordingProvider) Embedder() (Embedder, bool) { return p.inner.Embedder() }

// Transcriber returns the inner provider's; its calls are not recorded.
func (p *RecordingProvider) Transcriber() (Transcriber, bool) { return p.inner.Transcriber() }

// ImageGenerator returns the inner provider's; its calls are not recorded.
func (p *RecordingProvider) ImageGenerator() (ImageGenerator, bool) { return p.inner.ImageGenerator() }

// SpeechGenerator returns the inner provider's; its calls are not recorded.
func (p *RecordingProvider) SpeechGenerator() (SpeechGenerator, bool) {
	return p.inner.SpeechGenerator()
}

// Decider returns the inner provider's; a cassette holds no decisions, so its calls are not recorded.
func (p *RecordingProvider) Decider() (Decider, bool) { return p.inner.Decider() }

func (p *RecordingProvider) Close() error {
	return p.inner.Close()
}

func (c *recordingChat) Capabilities() ChatCapabilitySet { return c.inner.Capabilities() }
func (c *recordingChat) MinOutputTokens() uint32         { return c.inner.MinOutputTokens() }

func (c *recordingChat) Dispatch(ctx context.Context, req LlmRequest) (*LlmResponse, error) {
	// Of the request as it is now. Its error waits, so that a request the provider refuses fails with the provider's.
	digest, digestErr := RequestDigest(req)
	resp, err := c.inner.Dispatch(ctx, req)
	if err != nil {
		return nil, err
	}
	if digestErr != nil {
		return nil, digestErr
	}
	c.mu.Lock()
	c.entries = append(c.entries, CassetteEntry{
		RequestDigest: digest,
		Response:      cloneResponse(*resp),
	})
	c.mu.Unlock()
	return resp, nil
}

func (c *recordingChat) DispatchStream(ctx context.Context, req LlmRequest) (*ChunkStream, error) {
	return c.inner.DispatchStream(ctx, req)
}

// ReplayProvider replays recorded LlmCassette entries in per-digest FIFO order with no network access (spec §6.4).
// Its chat replays them and advertises the cassette's capabilities; it gives out no other call interface: no
// Decider, whatever its kind, as a cassette holds no decisions.
type ReplayProvider struct {
	NoCalls
	kind         ProviderKind
	capabilities ChatCapabilitySet
	mu           sync.Mutex
	queues       map[string][]LlmResponse
	closed       bool
}

func NewReplayProvider(kind ProviderKind, cassette LlmCassette) *ReplayProvider {
	queues := make(map[string][]LlmResponse)
	for _, entry := range cassette.Entries {
		queues[entry.RequestDigest] = append(queues[entry.RequestDigest], cloneResponse(entry.Response))
	}
	return &ReplayProvider{
		kind:         kind,
		capabilities: cassette.Capabilities.Clone(),
		queues:       queues,
	}
}

func (p *ReplayProvider) Name() string               { return "cassette-replay" }
func (p *ReplayProvider) Kind() ProviderKind         { return p.kind }
func (p *ReplayProvider) AuthMode() ProviderAuthMode { return AuthModeUnspecified }

// Chat returns the chat that replays the cassette.
func (p *ReplayProvider) Chat() (Chat, bool) { return replayChat{p}, true }

// replayChat is what ReplayProvider.Chat gives out.
type replayChat struct{ p *ReplayProvider }

func (c replayChat) Capabilities() ChatCapabilitySet { return c.p.capabilities.Clone() }
func (c replayChat) MinOutputTokens() uint32         { return 1 }

func (c replayChat) Dispatch(ctx context.Context, req LlmRequest) (*LlmResponse, error) {
	if err := c.p.checkOpen(ctx); err != nil {
		return nil, err
	}
	digest, err := RequestDigest(req)
	if err != nil {
		return nil, err
	}
	p := c.p
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed {
		return nil, NewConfigurationError(errProviderClosed)
	}
	q := p.queues[digest]
	if len(q) > 0 {
		resp := cloneResponse(q[0])
		p.queues[digest] = q[1:]
		return &resp, nil
	}
	return nil, NewInternalError(fmt.Sprintf("cassette miss for request digest %s", digest))
}

func (c replayChat) DispatchStream(ctx context.Context, _ LlmRequest) (*ChunkStream, error) {
	if err := c.p.checkOpen(ctx); err != nil {
		return nil, err
	}
	return nil, NewCapabilityUnsupportedError(CapabilityStreaming)
}

func (p *ReplayProvider) ListModels(ctx context.Context) ([]ModelInfo, error) {
	if err := p.checkOpen(ctx); err != nil {
		return nil, err
	}
	return nil, NewConfigurationError("ReplayProvider does not support ListModels")
}

// checkOpen refuses a call whose context is already done (cancelled), then a call after Close (configuration),
// in the order of spec §6.4.
func (p *ReplayProvider) checkOpen(ctx context.Context) error {
	if ctx != nil && ctx.Err() != nil {
		return NewCancelledError()
	}
	p.mu.Lock()
	closed := p.closed
	p.mu.Unlock()
	if closed {
		return NewConfigurationError(errProviderClosed)
	}
	return nil
}

func (p *ReplayProvider) Close() error {
	p.mu.Lock()
	p.closed = true
	p.mu.Unlock()
	return nil
}

// cloneResponse deep-copies a response: a cassette owns its responses, so a caller's change to a response it was
// given never reaches a recorded entry, a cassette or a later replay (docs/guide/cassettes.md).
func cloneResponse(r LlmResponse) LlmResponse {
	out := r
	out.Usage = cloneUsage(r.Usage)
	if r.Content != nil {
		out.Content = make([]ContentBlock, len(r.Content))
		for i, block := range r.Content {
			out.Content[i] = cloneBlock(block)
		}
	}
	if r.UpstreamRoute != nil {
		out.UpstreamRoute = &UpstreamRoute{
			SettledCostUSD:  cloneString(r.UpstreamRoute.SettledCostUSD),
			ProviderReceipt: cloneString(r.UpstreamRoute.ProviderReceipt),
		}
	}
	return out
}

func cloneBlock(block ContentBlock) ContentBlock {
	switch b := block.(type) {
	case ToolUseBlock:
		b.Input = cloneJSONObject(b.Input)
		b.Signature = cloneString(b.Signature)
		b.Toolset = cloneString(b.Toolset)
		b.Namespace = cloneString(b.Namespace)
		return b
	case ThinkingBlock:
		b.Signature = cloneString(b.Signature)
		b.Encrypted = cloneString(b.Encrypted)
		return b
	case DocumentBlock:
		b.Filename = cloneString(b.Filename)
		return b
	case TextBlock:
		b.Citations = cloneCitations(b.Citations)
		b.Phase = cloneString(b.Phase)
		b.Signature = cloneString(b.Signature)
		return b
	case ProviderToolBlock:
		b.Data = cloneJSONObject(b.Data)
		return b
	case ToolResultBlock:
		b.Data = cloneJSONObject(b.Data)
		b.Media = slices.Clone(b.Media)
		for i, item := range b.Media {
			if media, ok := cloneBlock(item).(MediaBlock); ok {
				b.Media[i] = media
			}
		}
		return b
	case ImageBlock, RedactedThinkingBlock:
		return b
	}
	return block // a pointer to a variant (no adapter or decoded cassette makes one): passed through unchanged
}

func cloneCitations(citations []Citation) []Citation {
	out := slices.Clone(citations)
	for i, c := range out {
		out[i] = Citation{
			URL:         cloneString(c.URL),
			FileID:      cloneString(c.FileID),
			ContainerID: cloneString(c.ContainerID),
			Title:       cloneString(c.Title),
			CitedText:   cloneString(c.CitedText),
			Page:        clonePointer(c.Page),
			Start:       clonePointer(c.Start),
			End:         clonePointer(c.End),
			Encrypted:   cloneString(c.Encrypted),
		}
	}
	return out
}

func cloneString(s *string) *string { return clonePointer(s) }

// cloneUsage deep-copies a usage, so the holders of two copies never see each other's changes.
func cloneUsage(u *TokenUsage) *TokenUsage {
	if u == nil {
		return nil
	}
	return &TokenUsage{
		InputTokens:       clonePointer(u.InputTokens),
		OutputTokens:      clonePointer(u.OutputTokens),
		CachedTokens:      clonePointer(u.CachedTokens),
		WebSearchRequests: clonePointer(u.WebSearchRequests),
	}
}

func clonePointer[T any](p *T) *T {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}

func cloneJSONObject(m map[string]any) map[string]any {
	if m == nil {
		return nil
	}
	out := make(map[string]any, len(m))
	for k, v := range m {
		out[k] = cloneJSONValue(v)
	}
	return out
}

func cloneJSONValue(v any) any {
	switch x := v.(type) {
	case map[string]any:
		return cloneJSONObject(x)
	case []any:
		out := make([]any, len(x))
		for i, e := range x {
			out[i] = cloneJSONValue(e)
		}
		return out
	}
	return v // strings, numbers, booleans and null are values
}
