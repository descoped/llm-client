package llmclient

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"net/http"
	"strings"
	"unicode/utf8"
)

// SpeechGenerator reads a text aloud, with the provider's credential, limiter, retry policy and observer
// (spec §7.5). LlmProvider.SpeechGenerator gives it out; closing the provider ends it.
type SpeechGenerator interface {
	// GenerateSpeech returns the audio of req.Input read aloud.
	GenerateSpeech(ctx context.Context, req SpeechRequest) (*SpeechResponse, error)
}

// SpeechGenerator reports that the provider has none.
func (ChatOnly) SpeechGenerator() (SpeechGenerator, bool) { return nil, false }

// SpeechFormat is the audio format of a speech request.
type SpeechFormat string

const (
	SpeechFormatWAV SpeechFormat = "wav"
	// SpeechFormatPCM is 16-bit samples without a header.
	SpeechFormatPCM SpeechFormat = "pcm"
	SpeechFormatMP3 SpeechFormat = "mp3"
)

func (f SpeechFormat) IsValid() bool {
	switch f {
	case SpeechFormatWAV, SpeechFormatPCM, SpeechFormatMP3:
		return true
	}
	return false
}

// SpeechRequest holds a text to read aloud with SpeechGenerator.GenerateSpeech (spec §7.5).
type SpeechRequest struct {
	Model string `json:"model"`
	// Input is the text to read.
	Input string `json:"input"`
	// Format is required: the providers' defaults differ.
	Format SpeechFormat `json:"format"`
	// Voice is the provider's name for a voice.
	Voice *string `json:"voice,omitempty"`
	// Instructions say how to speak: tone, pace, accent.
	Instructions *string `json:"instructions,omitempty"`
	// Speed is how fast, 1 being the model's own pace.
	Speed *float64 `json:"speed,omitempty"`
	// ProviderOptions are settings of the provider that the request has no field for, by its own names (spec §7).
	ProviderOptions map[string]any `json:"provider_options,omitempty"`
}

func (r *SpeechRequest) UnmarshalJSON(data []byte) error {
	raw, err := decodeStrictObject(data, allowedKeys("model", "input", "format", "voice", "instructions", "speed",
		"provider_options"))
	if err != nil {
		return err
	}
	var out SpeechRequest
	var format string
	for key, target := range map[string]*string{"model": &out.Model, "input": &out.Input, "format": &format} {
		text, err := decodeOptionalString(raw, key)
		if err != nil {
			return err
		}
		if text == nil {
			return fmt.Errorf("speech request missing required field %q", key)
		}
		*target = *text
	}
	out.Format = SpeechFormat(format)
	if !out.Format.IsValid() {
		return fmt.Errorf("unknown speech format %q", format)
	}
	if out.Voice, err = decodeOptionalString(raw, "voice"); err != nil {
		return err
	}
	if out.Instructions, err = decodeOptionalString(raw, "instructions"); err != nil {
		return err
	}
	if out.Speed, err = decodeOptional[float64](raw, "speed"); err != nil {
		return err
	}
	if out.ProviderOptions, err = decodeProviderOptions(raw); err != nil {
		return err
	}
	*r = out
	return nil
}

// SpeechUsage is what the provider counted for one GenerateSpeech call; a field is nil when the provider does not
// report it.
type SpeechUsage struct {
	InputTokens  *uint64 `json:"input_tokens,omitempty"`
	OutputTokens *uint64 `json:"output_tokens,omitempty"`
}

// SpeechResponse is the audio of a SpeechRequest.
type SpeechResponse struct {
	// Audio is never empty.
	Audio []byte `json:"audio"`
	// MediaType is as the provider states it, with its parameters, such as "audio/pcm;rate=24000".
	MediaType string `json:"media_type"`
	// Model is the model the provider names in its answer, nil when it names none.
	Model *string `json:"model,omitempty"`
	// Usage is nil when the provider reports no count.
	Usage *SpeechUsage `json:"usage,omitempty"`
}

func (r SpeechResponse) String() string {
	return fmt.Sprintf("{%s <%d bytes>}", r.MediaType, len(r.Audio))
}

// httpSpeechGenerator is the speech generator of every adapter that has one. It reaches into its provider, which
// keeps the only copy of the secret and can be closed.
type httpSpeechGenerator struct {
	kind          ProviderKind
	egress        *httpEgress
	checkOpen     func(ctx context.Context) error
	url           func(req SpeechRequest) (string, error)
	body          func(req SpeechRequest) (callBody, error)
	applyHeaders  func(req *http.Request, stream bool) error
	classifyError func(r errorResponse, model string) *LlmProviderError
	// read reads the answer; contentType is its header, empty when it has none.
	read func(contentType string, raw []byte, req SpeechRequest) (*SpeechResponse, error)
}

func (g *httpSpeechGenerator) GenerateSpeech(ctx context.Context, req SpeechRequest) (*SpeechResponse, error) {
	if err := g.checkOpen(ctx); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := checkSpeechRequest(g.kind, req); err != nil {
		return nil, err
	}
	payload, err := g.body(req)
	if err != nil {
		return nil, err
	}
	endpoint, err := g.url(req)
	if err != nil {
		return nil, err
	}
	return unaryTypedCall(g.egress, ctx, generateSpeechCall(req.Model),
		func(reqCtx context.Context) (*http.Request, error) {
			httpReq, err := http.NewRequestWithContext(reqCtx, http.MethodPost, endpoint, bytes.NewReader(payload.content))
			if err != nil {
				return nil, NewConfigurationError(fmt.Sprintf("build HTTP request: %v", err))
			}
			if err := g.applyHeaders(httpReq, false); err != nil {
				return nil, err
			}
			httpReq.Header.Set("Content-Type", payload.contentType)
			return httpReq, nil
		},
		func(r errorResponse) *LlmProviderError { return g.classifyError(r, req.Model) },
		func(contentType string, raw []byte) (*SpeechResponse, error) { return g.read(contentType, raw, req) },
		speechCallUsage,
	)
}

// speechCallUsage is the tokens of a GenerateSpeech call as an event and a limiter get them, nil when the provider
// reports none.
func speechCallUsage(resp *SpeechResponse) *TokenUsage {
	if resp.Usage == nil {
		return nil
	}
	return countedTokens(resp.Usage.InputTokens, resp.Usage.OutputTokens)
}

// checkSpeechRequest runs the checks of the request before any HTTP call, in the spec's order.
func checkSpeechRequest(kind ProviderKind, req SpeechRequest) error {
	if strings.TrimSpace(req.Model) == "" {
		return NewConfigurationError("request.model must not be empty")
	}
	if req.Input == "" {
		return NewConfigurationError("request.input must not be empty")
	}
	if !req.Format.IsValid() {
		return NewConfigurationError("request.format must be wav, pcm or mp3")
	}
	texts := []string{req.Model, req.Input}
	for _, field := range []struct {
		name  string
		value *string
	}{{"voice", req.Voice}, {"instructions", req.Instructions}} {
		if field.value == nil {
			continue
		}
		if *field.value == "" {
			return NewConfigurationError("request." + field.name + " must not be empty")
		}
		texts = append(texts, *field.value)
	}
	if req.Speed != nil && (math.IsNaN(*req.Speed) || math.IsInf(*req.Speed, 0) || *req.Speed <= 0) {
		return NewConfigurationError("request.speed must be a finite number above 0")
	}
	if req.Speed != nil && kind == ProviderKindGemini {
		return NewConfigurationError(
			"this provider has no field for request.speed; ask for a pace in request.instructions")
	}
	for _, text := range texts {
		if !utf8.ValidString(text) {
			return NewConfigurationError(errNotWellFormed)
		}
	}
	return nil
}

// openAISpeechBody is the body of openai_compatible and OpenRouter; preferences is OpenRouter's provider object.
func openAISpeechBody(req SpeechRequest, preferences any) (callBody, error) {
	body := map[string]any{"model": req.Model, "input": req.Input, "response_format": string(req.Format)}
	if req.Voice != nil {
		body["voice"] = *req.Voice
	}
	if req.Instructions != nil {
		body["instructions"] = *req.Instructions
	}
	if req.Speed != nil {
		body["speed"] = *req.Speed
	}
	if preferences != nil {
		body["provider"] = preferences
	}
	return jsonCallBody(body, req.ProviderOptions)
}

func geminiSpeechFormat(format SpeechFormat) string {
	switch format {
	case SpeechFormatWAV:
		return "AUDIO_WAV"
	case SpeechFormatPCM:
		return "AUDIO_L16"
	case SpeechFormatMP3:
		return "AUDIO_MP3"
	}
	panic("unreachable: unknown speech format " + string(format))
}

// speechFormatType is the media type of a format, for an answer that does not state one.
func speechFormatType(format SpeechFormat) string {
	switch format {
	case SpeechFormatWAV:
		return "audio/wav"
	case SpeechFormatPCM:
		return "audio/pcm"
	case SpeechFormatMP3:
		return "audio/mpeg"
	}
	panic("unreachable: unknown speech format " + string(format))
}

func geminiSpeechBody(req SpeechRequest) (callBody, error) {
	part := map[string]any{"text": req.Input}
	if req.Instructions != nil {
		part["speechMetadata"] = map[string]any{"style": *req.Instructions}
	}
	config := map[string]any{"responseModalities": []any{"AUDIO"}}
	if req.Voice != nil {
		config["speechConfig"] = map[string]any{
			"voiceConfig": map[string]any{"prebuiltVoiceConfig": map[string]any{"voiceName": *req.Voice}},
		}
	}
	config["responseFormat"] = map[string]any{"audio": map[string]any{"mimeType": geminiSpeechFormat(req.Format)}}
	body := map[string]any{
		"contents":         []any{map[string]any{"role": "user", "parts": []any{part}}},
		"generationConfig": config,
	}
	return jsonCallBody(body, req.ProviderOptions)
}

// readAudio reads an answer of OpenAI's dialect: the body is the audio, and its Content-Type says what it is.
// A body not stated as audio that is a JSON object with a top-level error object is the upstream
// failure of spec §7, classified as on every other call of the dialect.
func readAudio(contentType string, raw []byte, req SpeechRequest, isOpenRouter bool) (*SpeechResponse, error) {
	format := req.Format
	stated := strings.TrimSpace(contentType)
	essence, _, _ := strings.Cut(stated, ";")
	essence = strings.ToLower(strings.TrimSpace(essence))
	if !strings.HasPrefix(essence, "audio/") {
		if answer, err := readAnswer(raw, "speech"); err == nil {
			if errObj, ok := jsonMap(answer, "error"); ok {
				return nil, classifyChatStreamError(answer, errObj, req.Model, isOpenRouter)
			}
		}
	}
	var mediaType string
	switch {
	// RFC 9110 §8.3: what a recipient assumes without a type.
	case essence == "" || essence == "application/octet-stream":
		mediaType = speechFormatType(format)
	case strings.HasPrefix(essence, "audio/"):
		mediaType = stated
	default:
		return nil, NewParseError("the answer is " + essence + ", not audio")
	}
	if len(raw) == 0 {
		return nil, NewParseError("the answer has no audio")
	}
	return &SpeechResponse{Audio: raw, MediaType: mediaType}, nil
}

// parseGeminiSpeech reads an answer of Gemini.
func parseGeminiSpeech(raw []byte) (*SpeechResponse, error) {
	answer, err := readAnswer(raw, "speech")
	if err != nil {
		return nil, err
	}
	candidate, err := finishedGeminiCandidate(answer, "speech")
	if err != nil {
		return nil, err
	}
	content, _ := jsonMap(candidate, "content")
	var files []map[string]any
	for _, part := range jsonObjects(content, "parts") {
		if file, ok := jsonMap(part, "inlineData"); ok {
			files = append(files, file)
		}
	}
	if len(files) != 1 {
		return nil, NewParseError(fmt.Sprintf("the answer has %d parts with audio, not one", len(files)))
	}
	mediaType := nonEmptyString(files[0], "mimeType")
	if mediaType == nil {
		return nil, NewParseError("the answer does not say what type the audio is")
	}
	text, _ := jsonString(files[0], "data")
	audio, ok := decodeBase64(text)
	if !ok {
		return nil, NewParseError("the audio of the answer is missing, empty or not base64")
	}
	resp := &SpeechResponse{Audio: audio, MediaType: *mediaType, Model: nonEmptyString(answer, "modelVersion")}
	if inputTokens, outputTokens := geminiTokenCounts(answer); inputTokens != nil || outputTokens != nil {
		resp.Usage = &SpeechUsage{InputTokens: inputTokens, OutputTokens: outputTokens}
	}
	return resp, nil
}
