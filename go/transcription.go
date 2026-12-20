package llmclient

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"
)

// Transcriber turns a recording into text, with the provider's credential, limiter, retry policy and observer
// (spec §7.3). LlmProvider.Transcriber gives it out; closing the provider ends it.
type Transcriber interface {
	// Transcribe returns the transcript of req.Audio.
	Transcribe(ctx context.Context, req TranscriptionRequest) (*TranscriptionResponse, error)
}

// Transcriber reports that the provider has none.
func (ChatOnly) Transcriber() (Transcriber, bool) { return nil, false }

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
}

func (r *TranscriptionRequest) UnmarshalJSON(data []byte) error {
	raw, err := decodeStrictObject(data, allowedKeys(
		"model", "audio", "languages", "vocabulary", "prompt", "word_timestamps", "speakers"))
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
	if out.Languages, err = decodeOptionalStrings(raw, "languages"); err != nil {
		return err
	}
	if out.Vocabulary, err = decodeOptionalStrings(raw, "vocabulary"); err != nil {
		return err
	}
	if prompt, ok := raw["prompt"]; ok && !isJSONNull(prompt) {
		text, err := decodeExactString(prompt)
		if err != nil {
			return err
		}
		out.Prompt = &text
	}
	for key, target := range map[string]*bool{"word_timestamps": &out.WordTimestamps, "speakers": &out.Speakers} {
		asked, err := decodeOptional[bool](raw, key)
		if err != nil {
			return err
		}
		*target = asked != nil && *asked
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

// TranscriptWord is one word and when it is said, in seconds from the start of the recording.
type TranscriptWord struct {
	Text    string  `json:"text"`
	Start   float64 `json:"start"`
	End     float64 `json:"end"`
	Speaker *string `json:"speaker,omitempty"`
}

// TranscriptionUsage is what the provider counted for one Transcribe call, in seconds or in tokens; a field is
// nil when the provider does not report it.
type TranscriptionUsage struct {
	AudioSeconds *float64 `json:"audio_seconds,omitempty"`
	InputTokens  *uint64  `json:"input_tokens,omitempty"`
	OutputTokens *uint64  `json:"output_tokens,omitempty"`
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

// callBody is a request body with its media type.
type callBody struct {
	contentType string
	content     []byte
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
	endpoint, err := t.url(req.Model)
	if err != nil {
		return nil, err
	}
	return unaryCall(t.egress, ctx, transcribeCall(req.Model),
		func(reqCtx context.Context) (*http.Request, error) {
			httpReq, err := http.NewRequestWithContext(reqCtx, http.MethodPost, endpoint, bytes.NewReader(payload.content))
			if err != nil {
				return nil, NewConfigurationError(fmt.Sprintf("build HTTP request: %v", err))
			}
			if err := t.applyHeaders(httpReq, false); err != nil {
				return nil, err
			}
			httpReq.Header.Set("Content-Type", payload.contentType)
			return httpReq, nil
		},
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
	if resp.Usage == nil || (resp.Usage.InputTokens == nil && resp.Usage.OutputTokens == nil) {
		return nil
	}
	usage := &TokenUsage{}
	if resp.Usage.InputTokens != nil {
		usage.InputTokens = *resp.Usage.InputTokens
	}
	if resp.Usage.OutputTokens != nil {
		usage.OutputTokens = *resp.Usage.OutputTokens
	}
	return usage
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
	case ProviderKindAnthropic:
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
	texts := append([]string{req.Model, audio.url}, req.Languages...)
	texts = append(texts, req.Vocabulary...)
	if req.Prompt != nil {
		texts = append(texts, *req.Prompt)
	}
	for _, text := range texts {
		if !utf8.ValidString(text) {
			return recording{}, NewConfigurationError(errNotWellFormed)
		}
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
		data, err := base64.StdEncoding.Strict().DecodeString(source.Data)
		// The decoder skips line breaks, which a base64 string has none of.
		if err != nil || len(data) == 0 || strings.ContainsAny(source.Data, "\r\n") {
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
	random := make([]byte, 32)
	if _, err := rand.Read(random); err != nil {
		return callBody{}, NewInternalError(fmt.Sprintf("random boundary: %v", err))
	}
	boundary := hex.EncodeToString(random)
	var form bytes.Buffer
	form.Grow(len(audio.bytes) + 1024)
	field := func(name, value string) {
		fmt.Fprintf(&form, "--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n", boundary, name, value)
	}
	field("model", req.Model)
	if req.Prompt != nil {
		field("prompt", *req.Prompt)
	}
	for _, language := range req.Languages {
		field(languageField, language)
	}
	for _, word := range req.Vocabulary {
		field("keywords[]", word)
	}
	if req.WordTimestamps {
		field("response_format", "verbose_json")
		field("timestamp_granularities[]", "word")
	}
	fmt.Fprintf(&form,
		"--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.%s\"\r\nContent-Type: %s\r\n\r\n",
		boundary, audioFormat(audio.mediaType), audio.mediaType)
	form.Write(audio.bytes)
	fmt.Fprintf(&form, "\r\n--%s--\r\n", boundary)
	return callBody{contentType: "multipart/form-data; boundary=" + boundary, content: form.Bytes()}, nil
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
	return jsonCallBody(body)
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
	})
}

func jsonCallBody(body map[string]any) (callBody, error) {
	content, err := marshalJSONNoEscape(body)
	if err != nil {
		return callBody{}, NewInternalError(fmt.Sprintf("marshal transcription request: %v", err))
	}
	return callBody{contentType: "application/json", content: content}, nil
}

func readTranscriptionAnswer(raw []byte) (map[string]any, error) {
	answer, err := decodeJSONMap(raw)
	if err != nil {
		return nil, NewParseError(fmt.Sprintf("decode transcription: %v", err))
	}
	return answer, nil
}

// parseOpenAITranscript reads an answer of OpenAI's dialect.
func parseOpenAITranscript(raw []byte, model string, isOpenRouter bool) (*TranscriptionResponse, error) {
	answer, err := readTranscriptionAnswer(raw)
	if err != nil {
		return nil, err
	}
	if errObj, ok := jsonMap(answer, "error"); ok {
		return nil, classifyChatStreamError(answer, errObj, model, isOpenRouter)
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
	resp.Usage = transcriptionUsage(length, tokenCountSum(usage, "input_tokens"), tokenCountSum(usage, "output_tokens"))
	if isOpenRouter {
		if resp.UpstreamRoute, err = parseOpenRouterRoute(answer); err != nil {
			return nil, err
		}
	}
	return resp, nil
}

func parseGeminiTranscript(raw []byte, _ string) (*TranscriptionResponse, error) {
	answer, err := readTranscriptionAnswer(raw)
	if err != nil {
		return nil, err
	}
	var candidate map[string]any
	var reason *string
	if candidates := jsonObjects(answer, "candidates"); len(candidates) > 0 {
		candidate = candidates[0]
		reason = nonEmptyString(candidate, "finishReason")
	} else {
		feedback, _ := jsonMap(answer, "promptFeedback")
		if reason = nonEmptyString(feedback, "blockReason"); reason == nil {
			return nil, NewParseError("the transcription answer has no candidate")
		}
	}
	finish := mapGeminiFinishReason("", false)
	if reason != nil {
		finish = mapGeminiFinishReason(*reason, true)
	}
	switch f := finish.(type) {
	case FinishReasonFiltered:
		return nil, NewFilteredError(f.Reason)
	case FinishReasonMaxTokens:
		return nil, NewParseError("the transcript is cut off at the model's output limit")
	case FinishReasonEndTurn, FinishReasonStopSequence, FinishReasonToolUse, FinishReasonPaused:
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
	usage, _ := jsonMap(answer, "usageMetadata")
	resp.Usage = transcriptionUsage(nil,
		tokenCountSum(usage, "promptTokenCount", "toolUsePromptTokenCount"),
		tokenCountSum(usage, "candidatesTokenCount", "thoughtsTokenCount"))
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

// jsonObjects returns the objects of a list; another entry is a nil map, so what it lacks is refused.
func jsonObjects(m map[string]any, key string) []map[string]any {
	list, _ := jsonSlice(m, key)
	objects := make([]map[string]any, 0, len(list))
	for _, entry := range list {
		object, _ := entry.(map[string]any)
		objects = append(objects, object)
	}
	return objects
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

// tokenCountSum is the sum of the counts that are there, nil when none is.
func tokenCountSum(usage map[string]any, keys ...string) *uint64 {
	var sum *uint64
	for _, key := range keys {
		if n, ok := jsonTokenCount(usage, key); ok {
			if sum != nil {
				n = sumTokenCounts(*sum, n)
			}
			sum = &n
		}
	}
	return sum
}

func transcriptionUsage(audioSeconds *float64, inputTokens, outputTokens *uint64) *TranscriptionUsage {
	if audioSeconds == nil && inputTokens == nil && outputTokens == nil {
		return nil
	}
	return &TranscriptionUsage{AudioSeconds: audioSeconds, InputTokens: inputTokens, OutputTokens: outputTokens}
}
