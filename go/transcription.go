package llmclient

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

// Transcriber turns a recording into text, with the provider's credential, limiter, retry policy and observer
// (spec §7.3). Provider.Transcriber gives it out; closing the provider ends it.
type Transcriber interface {
	// Transcribe returns the transcript of req.Audio.
	Transcribe(ctx context.Context, req TranscriptionRequest) (*TranscriptionResponse, error)
}

// TranscriptionRequest holds a recording to turn into text with Transcriber.Transcribe (spec §7.3).
type TranscriptionRequest struct {
	Model string `json:"model"`
	// Audio is the recording: a Base64Source of an audio type, or a URLSource where the provider fetches one.
	Audio MediaSource `json:"audio"`
	// Languages are the languages that may be spoken, as the provider names them ("en"); most providers take one.
	Languages []string `json:"languages,omitempty"`
	// Vocabulary holds names and terms to expect.
	Vocabulary []string `json:"vocabulary,omitempty"`
	// Prompt says what the recording is about.
	Prompt *string `json:"prompt,omitempty"`
	// WordTimestamps asks for the start and end of every word.
	WordTimestamps bool `json:"word_timestamps,omitempty"`
	// Speakers asks who says what.
	Speakers bool `json:"speakers,omitempty"`
	// ProviderOptions are settings of the provider that the request has no field for, by its own names (spec §7).
	ProviderOptions map[string]any `json:"provider_options,omitempty"`
}

// UnmarshalJSON strictly decodes the JSON form; a refusal is a configuration error (spec §1.5).
func (r *TranscriptionRequest) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("TranscriptionRequest", &err)
	raw, err := decodeStrictObject(data, allowedKeys(
		"model", "audio", "languages", "vocabulary", "prompt", "word_timestamps", "speakers",
		"provider_options"))
	if err != nil {
		return err
	}
	modelRaw, ok := raw["model"]
	if !ok {
		return fmt.Errorf("transcription request missing required field \"model\"")
	}
	var out TranscriptionRequest
	if out.Model, err = decodeExactString(modelRaw); err != nil {
		return err
	}
	audioRaw, ok := raw["audio"]
	if !ok {
		return fmt.Errorf("transcription request missing required field \"audio\"")
	}
	if out.Audio, err = UnmarshalMediaSource(audioRaw); err != nil {
		return err
	}
	if out.Languages, err = decodeStringsOrNil(raw, "languages"); err != nil {
		return err
	}
	if out.Vocabulary, err = decodeStringsOrNil(raw, "vocabulary"); err != nil {
		return err
	}
	if out.Prompt, err = decodeOptionalString(raw, "prompt"); err != nil {
		return err
	}
	for key, target := range map[string]*bool{"word_timestamps": &out.WordTimestamps, "speakers": &out.Speakers} {
		asked, err := decodeOptional[bool](raw, key)
		if err != nil {
			return err
		}
		*target = asked != nil && *asked
	}
	if out.ProviderOptions, err = decodeProviderOptions(raw); err != nil {
		return err
	}
	*r = out
	return nil
}

// TranscriptSegment is a part of a transcript, as the provider divides it. Start and End are seconds from the
// start of the recording; a field is nil when the provider does not give it.
type TranscriptSegment struct {
	Text  string   `json:"text"`
	Start *float64 `json:"start,omitempty"`
	End   *float64 `json:"end,omitempty"`
	// Speaker is the label the provider gives who speaks.
	Speaker *string `json:"speaker,omitempty"`
	// Language is as the provider names it.
	Language *string `json:"language,omitempty"`
}

// UnmarshalJSON strictly decodes the JSON form; a refusal is a configuration error (spec §1.5).
func (s *TranscriptSegment) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("TranscriptSegment", &err)
	raw, err := decodeStrictObject(data, allowedKeys("text", "start", "end", "speaker", "language"))
	if err != nil {
		return err
	}
	var out TranscriptSegment
	if out.Text, err = decodeRequired[string](raw, "text"); err != nil {
		return err
	}
	if out.Start, err = decodeOptional[float64](raw, "start"); err != nil {
		return err
	}
	if out.End, err = decodeOptional[float64](raw, "end"); err != nil {
		return err
	}
	if out.Speaker, err = decodeOptionalString(raw, "speaker"); err != nil {
		return err
	}
	if out.Language, err = decodeOptionalString(raw, "language"); err != nil {
		return err
	}
	*s = out
	return nil
}

// TranscriptWord is one word and when it is said, in seconds from the start of the recording.
type TranscriptWord struct {
	Text    string  `json:"text"`
	Start   float64 `json:"start"`
	End     float64 `json:"end"`
	Speaker *string `json:"speaker,omitempty"`
}

// UnmarshalJSON strictly decodes the JSON form; a refusal is a configuration error (spec §1.5).
func (w *TranscriptWord) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("TranscriptWord", &err)
	raw, err := decodeStrictObject(data, allowedKeys("text", "start", "end", "speaker"))
	if err != nil {
		return err
	}
	var out TranscriptWord
	if out.Text, err = decodeRequired[string](raw, "text"); err != nil {
		return err
	}
	if out.Start, err = decodeRequired[float64](raw, "start"); err != nil {
		return err
	}
	if out.End, err = decodeRequired[float64](raw, "end"); err != nil {
		return err
	}
	if out.Speaker, err = decodeOptionalString(raw, "speaker"); err != nil {
		return err
	}
	*w = out
	return nil
}

// TranscriptionUsage is what the provider counted for one Transcribe call, in seconds or in tokens; a field is
// nil when the provider does not report it.
type TranscriptionUsage struct {
	AudioSeconds *float64 `json:"audio_seconds,omitempty"`
	InputTokens  *uint64  `json:"input_tokens,omitempty"`
	OutputTokens *uint64  `json:"output_tokens,omitempty"`
}

// UnmarshalJSON strictly decodes the JSON form, at least one count; a refusal is a configuration error (spec §1.5).
func (u *TranscriptionUsage) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("TranscriptionUsage", &err)
	raw, err := decodeStrictObject(data, allowedKeys("audio_seconds", "input_tokens", "output_tokens"))
	if err != nil {
		return err
	}
	var out TranscriptionUsage
	if out.AudioSeconds, err = decodeOptional[float64](raw, "audio_seconds"); err != nil {
		return err
	}
	if out.InputTokens, err = decodeOptional[uint64](raw, "input_tokens"); err != nil {
		return err
	}
	if out.OutputTokens, err = decodeOptional[uint64](raw, "output_tokens"); err != nil {
		return err
	}
	if out == (TranscriptionUsage{}) {
		return errUsageWithoutCount
	}
	*u = out
	return nil
}

// TranscriptionResponse is the transcript of a TranscriptionRequest.
type TranscriptionResponse struct {
	// Text is the whole transcript, empty when nothing is said.
	Text string `json:"text"`
	// Languages are the languages the provider found, as it names them.
	Languages []string `json:"languages"`
	// Segments are the parts the provider divides the transcript into, empty when it gives none.
	Segments []TranscriptSegment `json:"segments"`
	// Words are the words with their times, empty when none were asked for or given.
	Words []TranscriptWord `json:"words"`
	// Model is the model the provider names in its answer, nil when it names none.
	Model *string `json:"model,omitempty"`
	// Usage is nil when the provider reports no count.
	Usage         *TranscriptionUsage `json:"usage,omitempty"`
	UpstreamRoute *UpstreamRoute      `json:"upstream_route,omitempty"`
}

// MarshalJSON writes the JSON form.
func (r TranscriptionResponse) MarshalJSON() ([]byte, error) {
	type form TranscriptionResponse
	r.Languages = listOrEmpty(r.Languages)
	r.Segments = listOrEmpty(r.Segments)
	r.Words = listOrEmpty(r.Words)
	return json.Marshal(form(r))
}

// UnmarshalJSON strictly decodes the JSON form; a refusal is a configuration error (spec §1.5).
func (r *TranscriptionResponse) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("TranscriptionResponse", &err)
	raw, err := decodeStrictObject(data, allowedKeys("text", "languages", "segments", "words", "model", "usage",
		"upstream_route"))
	if err != nil {
		return err
	}
	var out TranscriptionResponse
	if out.Text, err = decodeRequired[string](raw, "text"); err != nil {
		return err
	}
	if out.Languages, err = decodeStringsOrEmpty(raw, "languages"); err != nil {
		return err
	}
	if out.Segments, err = decodeListOrEmpty[TranscriptSegment](raw, "segments"); err != nil {
		return err
	}
	if out.Words, err = decodeListOrEmpty[TranscriptWord](raw, "words"); err != nil {
		return err
	}
	if out.Model, err = decodeOptionalString(raw, "model"); err != nil {
		return err
	}
	if out.Usage, err = decodeOptional[TranscriptionUsage](raw, "usage"); err != nil {
		return err
	}
	if out.UpstreamRoute, err = decodeOptional[UpstreamRoute](raw, "upstream_route"); err != nil {
		return err
	}
	*r = out
	return nil
}

// recording is the audio of a request after the pre-flight: its bytes, or only a URL.
type recording struct {
	mediaType string
	base64    string
	bytes     []byte
	url       string
}

// httpTranscriber is the transcriber of every adapter that has one. It reaches into its provider, which keeps
// the only copy of the secret and can be closed.
type httpTranscriber struct {
	kind          ProviderKind
	egress        *httpEgress
	checkOpen     func(ctx context.Context) error
	url           func(model string) (string, error)
	body          func(req TranscriptionRequest, audio recording) (callBody, error)
	applyHeaders  func(req *http.Request, stream bool) error
	classifyError func(r errorResponse, model string) *LlmProviderError
	read          func(raw []byte, model string) (*TranscriptionResponse, error)
	readUsage     usageReader
}

func (t *httpTranscriber) Transcribe(ctx context.Context, req TranscriptionRequest) (*TranscriptionResponse, error) {
	if err := t.checkOpen(ctx); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	audio, err := checkTranscriptionRequest(t.kind, req)
	if err != nil {
		return nil, err
	}
	payload, err := t.body(req, audio)
	if err != nil {
		return nil, err
	}
	return unaryCall(t.egress, ctx, transcribeCall(req.Model, t.readUsage),
		// Built at each attempt, once admitted (spec §6.2.1).
		attemptPost{
			request:     req,
			url:         func() (string, error) { return t.url(req.Model) },
			encode:      payload.encode,
			headers:     func(r *http.Request) error { return t.applyHeaders(r, false) },
			contentType: payload.contentType,
		}.build,
		func(r errorResponse) *LlmProviderError { return t.classifyError(r, req.Model) },
		func(raw []byte) (*TranscriptionResponse, error) {
			resp, err := t.read(raw, req.Model)
			if err != nil {
				return nil, err
			}
			if err := checkTranscript(req, resp); err != nil {
				return nil, err
			}
			return resp, nil
		},
		transcribeCallUsage,
	)
}

// transcribeCallUsage is the tokens of a Transcribe call as an event and a limiter get them, nil when the
// provider reports none.
func transcribeCallUsage(resp *TranscriptionResponse) *TokenUsage {
	if resp.Usage == nil {
		return nil
	}
	return countedTokens(resp.Usage.InputTokens, resp.Usage.OutputTokens)
}

// transcriptionFields says which fields a provider takes; a request with another one is refused.
type transcriptionFields struct {
	url, manyLanguages, vocabulary, prompt, speakers bool
}

func transcriptionFieldsOf(kind ProviderKind) (transcriptionFields, error) {
	switch kind {
	case ProviderKindOpenAI:
		return transcriptionFields{manyLanguages: true, vocabulary: true, prompt: true}, nil
	case ProviderKindOpenAICompatible:
		return transcriptionFields{prompt: true}, nil
	case ProviderKindOpenRouter:
		return transcriptionFields{url: true, vocabulary: true, prompt: true, speakers: true}, nil
	case ProviderKindGemini:
		return transcriptionFields{url: true, manyLanguages: true, vocabulary: true, speakers: true}, nil
	case ProviderKindAnthropic, ProviderKindSystemOne:
	}
	return transcriptionFields{}, NewConfigurationError("this provider has no speech to text")
}

// checkTranscriptionRequest runs the checks of the request before any HTTP call, in the spec's order.
func checkTranscriptionRequest(kind ProviderKind, req TranscriptionRequest) (recording, error) {
	if strings.TrimSpace(req.Model) == "" {
		return recording{}, NewConfigurationError("request.model must not be empty")
	}
	if slices.Contains(req.Languages, "") {
		return recording{}, NewConfigurationError("request.languages must not hold an empty code")
	}
	if slices.Contains(req.Vocabulary, "") {
		return recording{}, NewConfigurationError("request.vocabulary must not hold an empty word")
	}
	if req.Prompt != nil && *req.Prompt == "" {
		return recording{}, NewConfigurationError("request.prompt must not be empty")
	}
	fields, err := transcriptionFieldsOf(kind)
	if err != nil {
		return recording{}, err
	}
	if !fields.manyLanguages && len(req.Languages) > 1 {
		return recording{}, NewConfigurationError("this provider takes one language")
	}
	if !fields.vocabulary && len(req.Vocabulary) > 0 {
		return recording{}, NewConfigurationError("this provider has no field for request.vocabulary")
	}
	if !fields.prompt && req.Prompt != nil {
		return recording{}, NewConfigurationError("this provider has no field for request.prompt")
	}
	if !fields.speakers && req.Speakers {
		return recording{}, NewConfigurationError("this provider has no field for request.speakers")
	}
	audio, err := checkRecording(kind, fields, req.Audio)
	if err != nil {
		return recording{}, err
	}
	return audio, nil
}

// audioType is a media type of audio, its subtype a token of RFC 6838.
var audioType = regexp.MustCompile(`^(?i:audio)/[A-Za-z0-9!#$&\-^_.+]+$`)

func checkRecording(kind ProviderKind, fields transcriptionFields, audio MediaSource) (recording, error) {
	switch source := audio.(type) {
	case URLSource:
		if !fields.url {
			return recording{}, NewConfigurationError("this provider takes a recording only as base64 data, not by URL")
		}
		if strings.TrimSpace(source.URL) == "" {
			return recording{}, NewConfigurationError("the url of a recording must not be empty")
		}
		return recording{url: source.URL}, nil
	case Base64Source:
		if !audioType.MatchString(source.MediaType) {
			return recording{}, NewConfigurationError("a recording must have an audio media type, such as audio/wav")
		}
		if kind != ProviderKindGemini && audioFormat(source.MediaType) == "" {
			return recording{}, NewConfigurationError(
				"this provider reads the format from the file name, and the recording's media type has none")
		}
		data, ok := decodeBase64(source.Data)
		if !ok {
			return recording{}, NewConfigurationError("the data of a recording must be base64 and not empty")
		}
		return recording{mediaType: source.MediaType, base64: source.Data, bytes: data}, nil
	}
	return recording{}, NewConfigurationError("request.audio must be a Base64Source or a URLSource")
}

// audioFormat is the ending of a file of this media type, which is also OpenRouter's format; empty when there
// is none.
func audioFormat(mediaType string) string {
	switch strings.ToLower(mediaType) {
	case "audio/mpeg", "audio/mp3":
		return "mp3"
	case "audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave":
		return "wav"
	case "audio/flac", "audio/x-flac":
		return "flac"
	case "audio/ogg":
		return "ogg"
	case "audio/webm":
		return "webm"
	case "audio/mp4", "audio/m4a", "audio/x-m4a":
		return "m4a"
	}
	return ""
}

// openAITranscriptionBody is the multipart/form-data body (RFC 7578) of OpenAI's dialect; languageField is
// languages[] (OpenAI) or language.
func openAITranscriptionBody(req TranscriptionRequest, audio recording, languageField string) (callBody, error) {
	fields := []formField{{"model", req.Model}}
	if req.Prompt != nil {
		fields = append(fields, formField{"prompt", *req.Prompt})
	}
	for _, language := range req.Languages {
		fields = append(fields, formField{languageField, language})
	}
	for _, word := range req.Vocabulary {
		fields = append(fields, formField{"keywords[]", word})
	}
	if req.WordTimestamps {
		fields = append(fields, formField{"response_format", "verbose_json"}, formField{"timestamp_granularities[]", "word"})
	}
	file := formFile{"file", "audio." + audioFormat(audio.mediaType), audio.mediaType, audio.bytes}
	return formCallBody(fields, []formFile{file}, req.ProviderOptions)
}

// openRouterTranscriptionBody is the body of OpenRouter; preferences is its provider object.
func openRouterTranscriptionBody(req TranscriptionRequest, audio recording, preferences any) (callBody, error) {
	input := map[string]any{"url": audio.url}
	if audio.url == "" {
		input = map[string]any{"data": audio.base64, "format": audioFormat(audio.mediaType)}
	}
	body := map[string]any{"model": req.Model, "input_audio": input}
	if len(req.Languages) > 0 {
		body["language"] = req.Languages[0]
	}
	if len(req.Vocabulary) > 0 {
		body["keyterms"] = req.Vocabulary
	}
	if req.Prompt != nil {
		body["prompt"] = *req.Prompt
	}
	if req.WordTimestamps || req.Speakers {
		body["response_format"] = "verbose_json"
	}
	if req.WordTimestamps {
		body["timestamp_granularities"] = []string{"word"}
	}
	if req.Speakers {
		body["diarize"] = true
	}
	if preferences != nil {
		body["provider"] = preferences
	}
	return jsonCallBody(body, req.ProviderOptions)
}

func geminiTranscriptionBody(req TranscriptionRequest, audio recording) (callBody, error) {
	part := map[string]any{"fileData": map[string]any{"fileUri": audio.url}}
	if audio.url == "" {
		part = map[string]any{"inlineData": map[string]any{"mimeType": audio.mediaType, "data": audio.base64}}
	}
	config := map[string]any{}
	if len(req.Languages) > 0 {
		config["languageCodes"] = req.Languages
	}
	if len(req.Vocabulary) > 0 {
		config["customVocabulary"] = req.Vocabulary
	}
	if req.WordTimestamps {
		config["wordTimestamp"] = true
	}
	if req.Speakers {
		config["diarization"] = true
	}
	return jsonCallBody(map[string]any{
		"contents":         []any{map[string]any{"role": "user", "parts": []any{part}}},
		"generationConfig": map[string]any{"audioTranscriptionConfig": config},
	}, req.ProviderOptions)
}

// parseOpenAITranscript reads an answer of OpenAI's dialect.
func parseOpenAITranscript(kind ProviderKind, raw []byte, model string) (*TranscriptionResponse, error) {
	answer, err := readAnswer(raw, "transcription")
	if err != nil {
		return nil, err
	}
	if err := refuseOpenAIDialectError(kind, answer, model); err != nil {
		return nil, err
	}
	text, ok := jsonString(answer, "text")
	if !ok {
		return nil, NewParseError("the transcription answer has no text")
	}
	resp := newTranscript(text)
	for _, entry := range jsonObjects(answer, "languages") {
		if code := nonEmptyString(entry, "code"); code != nil {
			resp.Languages = append(resp.Languages, *code)
		}
	}
	if language := nonEmptyString(answer, "language"); len(resp.Languages) == 0 && language != nil {
		resp.Languages = append(resp.Languages, *language)
	}
	for _, entry := range jsonObjects(answer, "segments") {
		segment := TranscriptSegment{Speaker: transcriptSpeaker(entry)}
		if segment.Text, ok = jsonString(entry, "text"); !ok {
			return nil, NewParseError("a segment of the transcript has no text")
		}
		if segment.Start, segment.End, err = transcriptTimes(entry); err != nil {
			return nil, err
		}
		resp.Segments = append(resp.Segments, segment)
	}
	for _, entry := range jsonObjects(answer, "words") {
		start, end, err := transcriptTimes(entry)
		if err != nil {
			return nil, err
		}
		if err := resp.addWord(entry, start, end, transcriptSpeaker(entry)); err != nil {
			return nil, err
		}
	}
	resp.Model = nonEmptyString(answer, "model")
	usage, _ := jsonMap(answer, "usage")
	var length *float64
	if seconds, ok := jsonSeconds(usage["seconds"]); ok {
		length = &seconds
	}
	inputTokens, outputTokens := openAITranscriptTokens(answer)
	resp.Usage = transcriptionUsage(length, inputTokens, outputTokens)
	if kind == ProviderKindOpenRouter {
		if resp.UpstreamRoute, err = parseOpenRouterRoute(answer); err != nil {
			return nil, err
		}
	}
	return resp, nil
}

func parseGeminiTranscript(raw []byte, model string) (*TranscriptionResponse, error) {
	answer, err := readGeminiAnswer(raw, "transcription", model)
	if err != nil {
		return nil, err
	}
	candidate, err := finishedGeminiCandidate(answer, "transcription")
	if err != nil {
		return nil, err
	}
	resp := newTranscript("")
	var texts []string
	content, _ := jsonMap(candidate, "content")
	for _, part := range jsonObjects(content, "parts") {
		heard, ok := jsonMap(part, "audioTranscription")
		if !ok {
			if nonEmptyString(part, "text") != nil {
				return nil, NewParseError("the model answered with text instead of a transcript: it does not transcribe")
			}
			continue
		}
		segment := TranscriptSegment{
			Speaker:  nonEmptyString(heard, "speakerLabel"),
			Language: nonEmptyString(heard, "languageCode"),
		}
		if segment.Text, _ = jsonString(heard, "text"); segment.Text != "" {
			texts = append(texts, segment.Text)
		}
		if segment.Language != nil && !slices.Contains(resp.Languages, *segment.Language) {
			resp.Languages = append(resp.Languages, *segment.Language)
		}
		resp.Segments = append(resp.Segments, segment)
		for _, entry := range jsonObjects(heard, "words") {
			err := resp.addWord(entry, protoSeconds(entry, "startOffset"), protoSeconds(entry, "endOffset"), segment.Speaker)
			if err != nil {
				return nil, err
			}
		}
	}
	resp.Text = strings.Join(texts, " ")
	resp.Model = nonEmptyString(answer, "modelVersion")
	inputTokens, outputTokens := geminiTokenCounts(answer)
	resp.Usage = transcriptionUsage(nil, inputTokens, outputTokens)
	return resp, nil
}

func newTranscript(text string) *TranscriptionResponse {
	return &TranscriptionResponse{
		Text: text, Languages: []string{}, Segments: []TranscriptSegment{}, Words: []TranscriptWord{},
	}
}

// addWord appends a word, whose text and times every provider gives.
func (r *TranscriptionResponse) addWord(entry map[string]any, start, end *float64, speaker *string) error {
	text := nonEmptyString(entry, "word")
	if text == nil || start == nil || end == nil {
		return NewParseError("a word of the transcript lacks its text or a time")
	}
	r.Words = append(r.Words, TranscriptWord{Text: *text, Start: *start, End: *end, Speaker: speaker})
	return nil
}

// checkTranscript refuses a transcript without what was asked for: a server may ignore a field it does not know.
func checkTranscript(req TranscriptionRequest, resp *TranscriptionResponse) error {
	if resp.Text == "" {
		return nil
	}
	if req.WordTimestamps && len(resp.Words) == 0 {
		return NewParseError("the transcript has no word times, which were asked for")
	}
	named := slices.ContainsFunc(resp.Segments, func(s TranscriptSegment) bool { return s.Speaker != nil }) ||
		slices.ContainsFunc(resp.Words, func(w TranscriptWord) bool { return w.Speaker != nil })
	if req.Speakers && !named {
		return NewParseError("the transcript names no speaker, which was asked for")
	}
	return nil
}

// jsonSeconds reads a length of time as a JSON number.
func jsonSeconds(value any) (float64, bool) {
	number, ok := value.(json.Number)
	if !ok {
		return 0, false
	}
	seconds, err := number.Float64()
	return seconds, err == nil && seconds >= 0 && !math.IsInf(seconds, 0)
}

// transcriptTimes reads start and end, each nil when it is missing.
func transcriptTimes(entry map[string]any) (start, end *float64, err error) {
	for key, target := range map[string]**float64{"start": &start, "end": &end} {
		if entry[key] == nil {
			continue
		}
		seconds, ok := jsonSeconds(entry[key])
		if !ok {
			return nil, nil, NewParseError("a time of the transcript is no time")
		}
		*target = &seconds
	}
	return start, end, nil
}

// protoSeconds reads a protobuf JSON duration as seconds, nil when there is none.
func protoSeconds(entry map[string]any, key string) *float64 {
	text, _ := jsonString(entry, key)
	if _, ok := parseProtoDuration(text); !ok {
		return nil
	}
	seconds, err := strconv.ParseFloat(strings.TrimSuffix(text, "s"), 64)
	if err != nil {
		return nil
	}
	return &seconds
}

// transcriptSpeaker is the provider's label, or else its number for the speaker.
func transcriptSpeaker(entry map[string]any) *string {
	if label := nonEmptyString(entry, "speaker_label"); label != nil {
		return label
	}
	if label := nonEmptyString(entry, "speaker"); label != nil {
		return label
	}
	if number, ok := jsonTokenCount(entry, "speaker"); ok {
		label := strconv.FormatUint(number, 10)
		return &label
	}
	return nil
}

// openAITranscriptTokens is the input and output tokens of an answer of OpenAI's dialect, nil when it reports none.
func openAITranscriptTokens(answer map[string]any) (inputTokens, outputTokens *uint64) {
	usage, _ := jsonMap(answer, "usage")
	return tokenCountSum(usage, "input_tokens"), tokenCountSum(usage, "output_tokens")
}

// readOpenAITranscriptUsage is openAITranscriptTokens as an event and a limiter get them.
func readOpenAITranscriptUsage(answer map[string]any) *TokenUsage {
	return countedTokens(openAITranscriptTokens(answer))
}

func transcriptionUsage(audioSeconds *float64, inputTokens, outputTokens *uint64) *TranscriptionUsage {
	if audioSeconds == nil && inputTokens == nil && outputTokens == nil {
		return nil
	}
	return &TranscriptionUsage{AudioSeconds: audioSeconds, InputTokens: inputTokens, OutputTokens: outputTokens}
}
