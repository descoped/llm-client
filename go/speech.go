package llmclient

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"math"
	"net/http"
	"strings"
)

// SpeechGenerator reads a text aloud, with the provider's credential, limiter, retry policy and observer
// (spec §7.5). Provider.SpeechGenerator gives it out; closing the provider ends it.
type SpeechGenerator interface {
	// GenerateSpeech returns the audio of req.Input read aloud.
	GenerateSpeech(ctx context.Context, req SpeechRequest) (*SpeechResponse, error)
	// GenerateSpeechStream gives the same audio as it is made. Cancelling ctx or closing the stream ends the call.
	GenerateSpeechStream(ctx context.Context, req SpeechRequest) (*SpeechStream, error)
}

// SpeechChunk is a chunk of SpeechGenerator.GenerateSpeechStream (spec §7.5), a closed sum type (2 variants)
// sealed by an unexported marker method: SpeechAudioChunk and SpeechEndChunk. Its JSON form has the bytes as
// base64.
type SpeechChunk interface {
	isSpeechChunk()
	SpeechChunkKind() string
}

// SpeechAudioChunk is a piece of the audio, never empty; the pieces joined in order are the audio.
type SpeechAudioChunk struct {
	Data []byte
	// MediaType is as the provider states it for this piece, with its parameters.
	MediaType string
}

// SpeechEndChunk is the last chunk of a stream that ended well, once, after at least one SpeechAudioChunk.
type SpeechEndChunk struct {
	// Model is the model the provider names in its answer, nil when it names none.
	Model *string
	// Usage is nil when the provider reports no count.
	Usage *SpeechUsage
}

func (SpeechAudioChunk) isSpeechChunk() { /* seals the SpeechChunk union */ }
func (SpeechEndChunk) isSpeechChunk()   { /* seals the SpeechChunk union */ }

func (SpeechAudioChunk) SpeechChunkKind() string { return "audio" }
func (SpeechEndChunk) SpeechChunkKind() string   { return "end" }

func (c SpeechAudioChunk) String() string {
	return fmt.Sprintf("{%s <%d bytes>}", c.MediaType, len(c.Data))
}

func (c SpeechAudioChunk) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind      string `json:"kind"`
		Data      []byte `json:"data"`
		MediaType string `json:"media_type"`
	}{Kind: "audio", Data: listOrEmpty(c.Data), MediaType: c.MediaType})
}

func (c SpeechEndChunk) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind  string       `json:"kind"`
		Model *string      `json:"model,omitempty"`
		Usage *SpeechUsage `json:"usage,omitempty"`
	}{Kind: "end", Model: c.Model, Usage: c.Usage})
}

// UnmarshalSpeechChunk strictly decodes any SpeechChunk variant; a refusal is a configuration error (spec §1.5).
func UnmarshalSpeechChunk(data []byte) (chunk SpeechChunk, err error) {
	defer refuseAsConfiguration("SpeechChunk", &err)
	kind, raw, err := decodeTaggedObject(data)
	if err != nil {
		return nil, err
	}
	switch kind {
	case "audio":
		return unmarshalSpeechAudioChunk(raw)
	case "end":
		return unmarshalSpeechEndChunk(raw)
	default:
		return nil, fmt.Errorf("unknown speech chunk kind %q", kind)
	}
}

func unmarshalSpeechAudioChunk(raw map[string]json.RawMessage) (SpeechChunk, error) {
	if err := checkAllowedKeys(raw, allowedKeys("kind", "data", "media_type")); err != nil {
		return nil, err
	}
	data, err := decodeBytes(raw, "data")
	if err != nil {
		return nil, err
	}
	mediaType, err := decodeRequired[string](raw, "media_type")
	if err != nil {
		return nil, err
	}
	return SpeechAudioChunk{Data: data, MediaType: mediaType}, nil
}

func unmarshalSpeechEndChunk(raw map[string]json.RawMessage) (SpeechChunk, error) {
	if err := checkAllowedKeys(raw, allowedKeys("kind", "model", "usage")); err != nil {
		return nil, err
	}
	model, err := decodeOptionalString(raw, "model")
	if err != nil {
		return nil, err
	}
	usage, err := decodeOptional[SpeechUsage](raw, "usage")
	if err != nil {
		return nil, err
	}
	return SpeechEndChunk{Model: model, Usage: usage}, nil
}

// isSpeechOutput is whether a chunk is output, for the time to the first one.
func isSpeechOutput(chunk SpeechChunk) bool {
	switch chunk.(type) {
	case SpeechAudioChunk:
		return true
	case SpeechEndChunk:
		return false
	}
	return false
}

// SpeechStream is the audio of SpeechGenerator.GenerateSpeechStream as it is made, with Close() and
// range-over-func support, as ChunkStream. An error ends it after the chunks before it. A SpeechGenerator of your
// own makes it with NewSpeechStream; one that was not made, such as the zero value, fails every call with
// configuration.
type SpeechStream struct {
	r *chunkReader[SpeechChunk]
}

// NewSpeechStream makes the SpeechStream of a SpeechGenerator of your own from chunks, read as NewChunkStream reads
// its chunks: one at a time in a goroutine of its own, ended by an error, cancelled when ctx is done, and stopped by
// Close, which waits for chunks to return; a panic in chunks is raised again in the consumer. A nil chunks gives a
// stream that fails every call with configuration.
func NewSpeechStream(ctx context.Context, chunks iter.Seq2[SpeechChunk, error]) *SpeechStream {
	if chunks == nil {
		return &SpeechStream{}
	}
	return &SpeechStream{r: sequenceReader(ctx, chunks, isSpeechOutput)}
}

// Next pulls the next SpeechChunk from the stream.
// Returns (nil, false, nil) after the end chunk, or (nil, false, err) on stream error.
func (s *SpeechStream) Next() (SpeechChunk, bool, error) {
	if s == nil || s.r == nil {
		return nil, false, noStream("SpeechStream")
	}
	return s.r.next()
}

// All returns an iter.Seq2[SpeechChunk, error] suitable for Go range-over-func iteration.
func (s *SpeechStream) All() iter.Seq2[SpeechChunk, error] {
	if s == nil || s.r == nil {
		return failedSeq[SpeechChunk](noStream("SpeechStream"))
	}
	return s.r.all()
}

// Close promptly terminates the underlying stream and releases resources.
func (s *SpeechStream) Close() error {
	if s == nil || s.r == nil {
		return noStream("SpeechStream")
	}
	return s.r.close()
}

// SpeechFormat is the audio format of a speech request.
type SpeechFormat string

const (
	SpeechFormatWAV SpeechFormat = "wav"
	// SpeechFormatPCM is 16-bit samples without a header.
	SpeechFormatPCM SpeechFormat = "pcm"
	SpeechFormatMP3 SpeechFormat = "mp3"
	// SpeechFormatOpus is Opus in an Ogg container.
	SpeechFormatOpus SpeechFormat = "opus"
	SpeechFormatAAC  SpeechFormat = "aac"
	SpeechFormatFLAC SpeechFormat = "flac"
)

// AllSpeechFormats returns every closed variant of SpeechFormat.
func AllSpeechFormats() []SpeechFormat {
	return []SpeechFormat{
		SpeechFormatWAV, SpeechFormatPCM, SpeechFormatMP3,
		SpeechFormatOpus, SpeechFormatAAC, SpeechFormatFLAC,
	}
}

func (f SpeechFormat) IsValid() bool {
	switch f {
	case SpeechFormatWAV, SpeechFormatPCM, SpeechFormatMP3, SpeechFormatOpus, SpeechFormatAAC, SpeechFormatFLAC:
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

// UnmarshalJSON strictly decodes the JSON form; a refusal is a configuration error (spec §1.5).
func (r *SpeechRequest) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("SpeechRequest", &err)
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

// UnmarshalJSON strictly decodes the JSON form, at least one count; a refusal is a configuration error (spec §1.5).
func (u *SpeechUsage) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("SpeechUsage", &err)
	in, out, err := decodeInputAndOutputTokens(data)
	if err != nil {
		return err
	}
	*u = SpeechUsage{InputTokens: in, OutputTokens: out}
	return nil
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

// MarshalJSON writes the JSON form, with the bytes as base64.
func (r SpeechResponse) MarshalJSON() ([]byte, error) {
	type form SpeechResponse
	r.Audio = listOrEmpty(r.Audio)
	return json.Marshal(form(r))
}

// UnmarshalJSON strictly decodes the JSON form; a refusal is a configuration error (spec §1.5).
func (r *SpeechResponse) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("SpeechResponse", &err)
	raw, err := decodeStrictObject(data, allowedKeys("audio", "media_type", "model", "usage"))
	if err != nil {
		return err
	}
	var out SpeechResponse
	if out.Audio, err = decodeBytes(raw, "audio"); err != nil {
		return err
	}
	if out.MediaType, err = decodeRequired[string](raw, "media_type"); err != nil {
		return err
	}
	if out.Model, err = decodeOptionalString(raw, "model"); err != nil {
		return err
	}
	if out.Usage, err = decodeOptional[SpeechUsage](raw, "usage"); err != nil {
		return err
	}
	*r = out
	return nil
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
	// readUsage reads the usage of a unary answer; nil when the provider's answers state none.
	readUsage usageReader
	// streamURL is the URL of GenerateSpeechStream.
	streamURL func(req SpeechRequest) (string, error)
	// streamEvents is whether the stream is text/event-stream.
	streamEvents bool
	// streamDecoder reads the body of a stream whose 2xx head has contentType; nil when the head says the answer
	// is not audio, which read then reads whole.
	streamDecoder func(contentType string, req SpeechRequest) chunkDecoder[SpeechChunk]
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
	return unaryTypedCall(g.egress, ctx, generateSpeechCall(req.Model, g.readUsage),
		g.request(req, payload, g.url, false),
		func(r errorResponse) *LlmProviderError { return g.classifyError(r, req.Model) },
		func(contentType string, raw []byte) (*SpeechResponse, error) { return g.read(contentType, raw, req) },
		speechCallUsage,
	)
}

func (g *httpSpeechGenerator) GenerateSpeechStream(ctx context.Context, req SpeechRequest) (*SpeechStream, error) {
	if err := g.checkOpen(ctx); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := checkSpeechStreamRequest(g.kind, req); err != nil {
		return nil, err
	}
	payload, err := g.body(req)
	if err != nil {
		return nil, err
	}
	call := generateSpeechStreamCall(req.Model)
	head, err := g.egress.stream(ctx, call,
		g.request(req, payload, g.streamURL, g.streamEvents),
		func(r errorResponse) *LlmProviderError { return g.classifyError(r, req.Model) },
	)
	if err != nil {
		return nil, err
	}
	contentType := head.resp.Header.Get(headerContentType)
	decoder := g.streamDecoder(contentType, req)
	if decoder == nil {
		return nil, g.egress.refuseStream(ctx, call, head, func(body []byte) error {
			if _, err := g.read(contentType, body, req); err != nil {
				return err
			}
			return NewParseError("the answer is not audio")
		})
	}
	return &SpeechStream{r: spawnStream(g.egress, ctx, head, nil, decoder, isSpeechOutput)}, nil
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
		return NewConfigurationError("request.format must be wav, pcm, mp3, opus, aac or flac")
	}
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
	}
	if req.Speed != nil && (math.IsNaN(*req.Speed) || math.IsInf(*req.Speed, 0) || *req.Speed <= 0) {
		return NewConfigurationError("request.speed must be a finite number above 0")
	}
	if req.Speed != nil && kind == ProviderKindGemini {
		return NewConfigurationError(
			"this provider has no field for request.speed; ask for a pace in request.instructions")
	}
	return nil
}

// request builds the request of a call at each attempt, once it is admitted (spec §6.2.1): its text checked, its
// URL written and its body encoded.
func (g *httpSpeechGenerator) request(
	req SpeechRequest, payload callBody, url func(SpeechRequest) (string, error), events bool,
) func(context.Context) (*http.Request, error) {
	return attemptPost{
		request:     req,
		url:         func() (string, error) { return url(req) },
		encode:      payload.encode,
		headers:     func(r *http.Request) error { return g.applyHeaders(r, events) },
		contentType: payload.contentType,
	}.build
}

// checkSpeechStreamRequest is checkSpeechRequest, and wav on Gemini, whose pieces do not join into one file.
func checkSpeechStreamRequest(kind ProviderKind, req SpeechRequest) error {
	if err := checkSpeechRequest(kind, req); err != nil {
		return err
	}
	if kind == ProviderKindGemini && req.Format == SpeechFormatWAV {
		return NewConfigurationError("this provider cannot stream wav: the first piece of its stream is a whole " +
			"WAV file and every later piece raw samples; ask for pcm or mp3")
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

// geminiSpeechFormat is Gemini's name of an audio format; it has none for every format.
func geminiSpeechFormat(format SpeechFormat) (string, error) {
	switch format {
	case SpeechFormatWAV:
		return "AUDIO_WAV", nil
	case SpeechFormatPCM:
		return "AUDIO_L16", nil
	case SpeechFormatMP3:
		return "AUDIO_MP3", nil
	case SpeechFormatOpus, SpeechFormatAAC, SpeechFormatFLAC:
		return "", NewConfigurationError(
			"this provider cannot make " + string(format) + "; ask for wav, pcm or mp3")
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
	case SpeechFormatOpus:
		return "audio/ogg"
	case SpeechFormatAAC:
		return "audio/aac"
	case SpeechFormatFLAC:
		return "audio/flac"
	}
	panic("unreachable: unknown speech format " + string(format))
}

func geminiSpeechBody(req SpeechRequest) (callBody, error) {
	mimeType, err := geminiSpeechFormat(req.Format)
	if err != nil {
		return callBody{}, err
	}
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
	config["responseFormat"] = map[string]any{"audio": map[string]any{"mimeType": mimeType}}
	body := map[string]any{
		"contents":         []any{map[string]any{"role": "user", "parts": []any{part}}},
		"generationConfig": config,
	}
	return jsonCallBody(body, req.ProviderOptions)
}

// readAudio reads an answer of OpenAI's dialect: the body is the audio, and its Content-Type says what it is.
// A body not stated as audio that is a JSON object with a top-level error object is the upstream
// failure of spec §7, classified as on every other call of the dialect.
func readAudio(kind ProviderKind, contentType string, raw []byte, req SpeechRequest) (*SpeechResponse, error) {
	if essence := mediaEssence(contentType); !strings.HasPrefix(essence, "audio/") {
		if answer, err := readAnswer(raw, "speech"); err == nil {
			if err := refuseOpenAIDialectError(kind, answer, req.Model); err != nil {
				return nil, err
			}
		}
	}
	mediaType, ok := speechAudioType(contentType, req.Format)
	if !ok {
		return nil, NewParseError("the answer is " + mediaEssence(contentType) + ", not audio")
	}
	if len(raw) == 0 {
		return nil, NewParseError(errNoAudio)
	}
	return &SpeechResponse{Audio: raw, MediaType: mediaType}, nil
}

// errNoAudio is the parse error of an answer, unary or streamed, that holds no audio (spec §7.5).
const errNoAudio = "the answer has no audio"

// mediaEssence is the type and subtype of a media type, in lower case (RFC 9110 §8.3.1); empty when there is none.
func mediaEssence(contentType string) string {
	essence, _, _ := strings.Cut(strings.TrimSpace(contentType), ";")
	return strings.ToLower(strings.TrimSpace(essence))
}

// speechAudioType is the media type the head of an answer of OpenAI's dialect gives the audio, or false when the head
// says the answer is not audio.
func speechAudioType(contentType string, format SpeechFormat) (string, bool) {
	switch essence := mediaEssence(contentType); {
	// RFC 9110 §8.3: what a recipient assumes without a type.
	case essence == "" || essence == "application/octet-stream":
		return speechFormatType(format), true
	case strings.HasPrefix(essence, "audio/"):
		return strings.TrimSpace(contentType), true
	}
	return "", false
}

// openAIAudioDecoder is the stream decoder of OpenAI's dialect: the body is the audio, of the type its head
// states.
func openAIAudioDecoder(contentType string, req SpeechRequest) chunkDecoder[SpeechChunk] {
	mediaType, ok := speechAudioType(contentType, req.Format)
	if !ok {
		return nil
	}
	return &audioDecoder{mediaType: mediaType}
}

// audioDecoder reads a body that is audio of one media type: each piece of bytes is one audio chunk.
type audioDecoder struct {
	mediaType string
	heard     bool
}

func (d *audioDecoder) push(data []byte) ([]chunkItem[SpeechChunk], error) {
	d.heard = true
	return statedItems([]SpeechChunk{SpeechAudioChunk{Data: data, MediaType: d.mediaType}}, nil), nil
}

func (d *audioDecoder) finish() ([]chunkItem[SpeechChunk], error) {
	if !d.heard {
		return nil, NewParseError(errNoAudio)
	}
	return statedItems([]SpeechChunk{SpeechEndChunk{}}, nil), nil
}

func (d *audioDecoder) usage() *TokenUsage { return nil }

// parseGeminiSpeech reads an answer of Gemini.
func parseGeminiSpeech(raw []byte, model string) (*SpeechResponse, error) {
	answer, err := readGeminiAnswer(raw, "speech", model)
	if err != nil {
		return nil, err
	}
	candidate, err := finishedGeminiCandidate(answer, "speech")
	if err != nil {
		return nil, err
	}
	files := geminiInlineData(candidate)
	if len(files) != 1 {
		return nil, NewParseError(fmt.Sprintf("the answer has %d parts with audio, not one", len(files)))
	}
	mediaType, audio, err := readGeminiAudio(files[0])
	if err != nil {
		return nil, err
	}
	return &SpeechResponse{
		Audio:     audio,
		MediaType: mediaType,
		Model:     nonEmptyString(answer, "modelVersion"),
		Usage:     geminiSpeechUsage(answer),
	}, nil
}

// geminiInlineData is the inlineData of each part of a Gemini candidate.
func geminiInlineData(candidate map[string]any) []map[string]any {
	content, _ := jsonMap(candidate, "content")
	var files []map[string]any
	for _, part := range jsonObjects(content, "parts") {
		if file, ok := jsonMap(part, "inlineData"); ok {
			files = append(files, file)
		}
	}
	return files
}

// readGeminiAudio reads the media type and the bytes of one Gemini inlineData part.
func readGeminiAudio(file map[string]any) (string, []byte, error) {
	mediaType := nonEmptyString(file, "mimeType")
	if mediaType == nil {
		return "", nil, NewParseError("the answer does not say what type the audio is")
	}
	text, _ := jsonString(file, "data")
	audio, ok := decodeBase64(text)
	if !ok {
		return "", nil, NewParseError("the audio of the answer is missing, empty or not base64")
	}
	return *mediaType, audio, nil
}

// geminiSpeechUsage is the tokens of a Gemini answer, nil when it counts none.
func geminiSpeechUsage(answer map[string]any) *SpeechUsage {
	inputTokens, outputTokens := geminiTokenCounts(answer)
	if inputTokens == nil && outputTokens == nil {
		return nil
	}
	return &SpeechUsage{InputTokens: inputTokens, OutputTokens: outputTokens}
}

// geminiSpeechDecoder reads Gemini's streamGenerateContent events: each inlineData part is a piece of the audio,
// and the last modelVersion and the counts of all usageMetadata are the end chunk's.
type geminiSpeechDecoder struct {
	parser      *SSEParser
	model       string
	answerModel *string
	usageCounts map[string]any
	heard       bool
	finished    bool
}

func newGeminiSpeechDecoder(_ string, req SpeechRequest) chunkDecoder[SpeechChunk] {
	return &geminiSpeechDecoder{parser: NewSSEParser(), model: req.Model}
}

func (d *geminiSpeechDecoder) usage() *TokenUsage {
	return readGeminiTokenCounts(map[string]any{"usageMetadata": d.usageCounts})
}

func (d *geminiSpeechDecoder) push(data []byte) ([]chunkItem[SpeechChunk], error) {
	events, err := d.parser.PushBytes(data)
	if err != nil {
		return nil, sseErrorToProviderError(err)
	}
	return d.events(events)
}

func (d *geminiSpeechDecoder) finish() ([]chunkItem[SpeechChunk], error) {
	events, err := d.parser.Finish()
	if err != nil {
		return nil, sseErrorToProviderError(err)
	}
	out, err := d.events(events)
	if err != nil {
		return out, err
	}
	if !d.heard {
		return out, NewParseError(errNoAudio)
	}
	if !d.finished {
		return out, noAnswer("speech", "finishReason")
	}
	usage := geminiSpeechUsage(map[string]any{"usageMetadata": d.usageCounts})
	end := chunkItem[SpeechChunk]{chunk: SpeechEndChunk{Model: d.answerModel, Usage: usage}, usage: d.usage()}
	return append(out, end), nil
}

// events reads events as an answer of generate_speech is read; an event that the answer's rules refuse ends the
// stream with that error, after the audio of the events before it.
func (d *geminiSpeechDecoder) events(events []SSEEvent) ([]chunkItem[SpeechChunk], error) {
	var out []chunkItem[SpeechChunk]
	for _, ev := range events {
		data := strings.TrimSpace(ev.Data)
		if data == "" {
			continue
		}
		val, err := decodeJSONMap([]byte(data))
		if err != nil {
			return out, NewParseError(fmt.Sprintf("invalid Gemini SSE JSON: %v", err))
		}
		// Before anything that can fail: an event that fails states its usage too (spec §6.5).
		if usage, ok := jsonMap(val, "usageMetadata"); ok {
			d.usageCounts = mergeCounts(d.usageCounts, usage)
		}
		if err := refuseGeminiError(val, d.model); err != nil {
			return out, err
		}
		if model := nonEmptyString(val, "modelVersion"); model != nil {
			d.answerModel = model
		}
		_, hasCandidates := val["candidates"]
		_, hasFeedback := val["promptFeedback"]
		if !hasCandidates && !hasFeedback {
			continue
		}
		candidate, finished, err := readGeminiCandidate(val, "speech")
		if err != nil {
			return out, err
		}
		var pieces []SpeechChunk
		for _, file := range geminiInlineData(candidate) {
			mediaType, audio, err := readGeminiAudio(file)
			if err != nil {
				return out, err
			}
			pieces = append(pieces, SpeechAudioChunk{Data: audio, MediaType: mediaType})
		}
		d.finished = d.finished || finished
		d.heard = d.heard || len(pieces) > 0
		out = append(out, statedItems(pieces, d.usage())...)
	}
	return out, nil
}
