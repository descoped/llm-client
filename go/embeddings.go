package llmclient

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"strings"
)

// Embedder turns texts into vectors, with the provider's credential, limiter, retry policy and observer
// (spec §7.2). Provider.Embedder gives it out; closing the provider ends it.
type Embedder interface {
	// Embed returns one vector per text, in the order of req.Inputs.
	Embed(ctx context.Context, req EmbeddingRequest) (*EmbeddingResponse, error)
}

// EmbeddingRequest holds texts to turn into vectors with Embedder.Embed (spec §7.2).
type EmbeddingRequest struct {
	Model string `json:"model"`
	// Inputs are the texts, one vector each. Nothing is split: the provider limits how many one call takes.
	Inputs []string `json:"inputs"`
	// Dimensions is the length of the vectors, for a model that can shorten them.
	Dimensions *uint32 `json:"dimensions,omitempty"`
	// InputType says what the texts are for, in the provider's own words (Gemini RETRIEVAL_QUERY, Cohere
	// through OpenRouter search_query). Refused by providers without a field for it.
	InputType *string `json:"input_type,omitempty"`
	// ProviderOptions are settings of the provider that the request has no field for, by its own names (spec §7).
	ProviderOptions map[string]any `json:"provider_options,omitempty"`
}

// UnmarshalJSON strictly decodes the JSON form; a refusal is a configuration error (spec §1.5).
func (r *EmbeddingRequest) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("EmbeddingRequest", &err)
	raw, err := decodeStrictObject(data, allowedKeys("model", "inputs", "dimensions", "input_type", "provider_options"))
	if err != nil {
		return err
	}
	modelRaw, ok := raw["model"]
	if !ok {
		return fmt.Errorf("embedding request missing required field \"model\"")
	}
	var out EmbeddingRequest
	if out.Model, err = decodeExactString(modelRaw); err != nil {
		return err
	}
	if out.Inputs, err = decodeOptionalStrings(raw, "inputs"); err != nil {
		return err
	}
	if out.Inputs == nil {
		return fmt.Errorf("embedding request missing required field \"inputs\"")
	}
	if out.Dimensions, err = decodeOptionalCount(raw, "dimensions"); err != nil {
		return err
	}
	if out.InputType, err = decodeOptionalString(raw, "input_type"); err != nil {
		return err
	}
	if out.ProviderOptions, err = decodeProviderOptions(raw); err != nil {
		return err
	}
	*r = out
	return nil
}

// MarshalJSON writes the JSON form.
func (r EmbeddingRequest) MarshalJSON() ([]byte, error) {
	type form EmbeddingRequest
	r.Inputs = listOrEmpty(r.Inputs)
	return json.Marshal(form(r))
}

// EmbeddingUsage is the token count of one Embed call, which has no output tokens.
type EmbeddingUsage struct {
	InputTokens uint64 `json:"input_tokens"`
}

// UnmarshalJSON strictly decodes the JSON form; a refusal is a configuration error (spec §1.5).
func (u *EmbeddingUsage) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("EmbeddingUsage", &err)
	raw, err := decodeStrictObject(data, allowedKeys("input_tokens"))
	if err != nil {
		return err
	}
	inputTokens, err := decodeInteger(raw, "input_tokens")
	if err != nil {
		return err
	}
	*u = EmbeddingUsage{InputTokens: inputTokens}
	return nil
}

// EmbeddingResponse holds the vectors of an EmbeddingRequest.
type EmbeddingResponse struct {
	// Embeddings holds one vector per text: Embeddings[i] belongs to Inputs[i].
	Embeddings [][]float32 `json:"embeddings"`
	// Model is the model the provider names in its answer, nil when it names none.
	Model *string `json:"model,omitempty"`
	// Usage is one count for the whole call, nil when the provider reports none.
	Usage         *EmbeddingUsage `json:"usage,omitempty"`
	UpstreamRoute *UpstreamRoute  `json:"upstream_route,omitempty"`
}

// MarshalJSON writes the JSON form, each number with the fewest digits that read back as the same float32.
func (r EmbeddingResponse) MarshalJSON() ([]byte, error) {
	type form EmbeddingResponse
	vectors := make([][]float32, 0, len(r.Embeddings))
	for _, vector := range r.Embeddings {
		vectors = append(vectors, listOrEmpty(vector))
	}
	r.Embeddings = vectors
	return json.Marshal(form(r))
}

// UnmarshalJSON strictly decodes the JSON form; a refusal is a configuration error (spec §1.5).
func (r *EmbeddingResponse) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("EmbeddingResponse", &err)
	raw, err := decodeStrictObject(data, allowedKeys("embeddings", "model", "usage", "upstream_route"))
	if err != nil {
		return err
	}
	vectors, err := decodeRequired[[]float32s](raw, "embeddings")
	if err != nil {
		return err
	}
	out := EmbeddingResponse{Embeddings: make([][]float32, 0, len(vectors))}
	for _, vector := range vectors {
		out.Embeddings = append(out.Embeddings, vector)
	}
	if out.Model, err = decodeOptionalString(raw, "model"); err != nil {
		return err
	}
	if out.Usage, err = decodeOptional[EmbeddingUsage](raw, "usage"); err != nil {
		return err
	}
	if out.UpstreamRoute, err = decodeOptional[UpstreamRoute](raw, "upstream_route"); err != nil {
		return err
	}
	*r = out
	return nil
}

// httpEmbedder is the embedder of every adapter that has one. It reaches into its provider, which keeps
// the only copy of the secret and can be closed.
type httpEmbedder struct {
	kind         ProviderKind
	egress       *httpEgress
	checkOpen    func(ctx context.Context) error
	url          func(model string) (string, error)
	body         func(req EmbeddingRequest) (map[string]any, error)
	applyHeaders func(req *http.Request, stream bool) error
	// classifyError is the error of an answer: a text that is too long, then the errors of every operation.
	classifyError func(r errorResponse, model string) *LlmProviderError
	read          func(raw []byte, req EmbeddingRequest) (*EmbeddingResponse, error)
	readUsage     usageReader
}

func (e *httpEmbedder) Embed(ctx context.Context, req EmbeddingRequest) (*EmbeddingResponse, error) {
	if err := e.checkOpen(ctx); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := checkEmbeddingRequest(e.kind, req); err != nil {
		return nil, err
	}
	body, err := e.body(req)
	if err != nil {
		return nil, err
	}
	return unaryCall(e.egress, ctx, embedCall(req.Model, e.readUsage),
		// Built at each attempt, once admitted (spec §6.2.1).
		attemptPost{
			request: req,
			url:     func() (string, error) { return e.url(req.Model) },
			encode:  func() ([]byte, error) { return attemptBody(body, "embeddings request") },
			headers: func(r *http.Request) error { return e.applyHeaders(r, false) },
		}.build,
		func(r errorResponse) *LlmProviderError { return e.classifyError(r, req.Model) },
		func(raw []byte) (*EmbeddingResponse, error) { return e.read(raw, req) },
		embedCallUsage,
	)
}

// embedCallUsage is the usage of an Embed call as an event and a limiter get it: it has no output.
func embedCallUsage(resp *EmbeddingResponse) *TokenUsage {
	if resp.Usage == nil {
		return nil
	}
	return &TokenUsage{InputTokens: clonePointer(&resp.Usage.InputTokens)}
}

// checkEmbeddingRequest runs the checks of the request before any HTTP call, in the spec's order.
func checkEmbeddingRequest(kind ProviderKind, req EmbeddingRequest) error {
	if strings.TrimSpace(req.Model) == "" {
		return NewConfigurationError("request.model must not be empty")
	}
	if len(req.Inputs) == 0 {
		return NewConfigurationError("request.inputs must not be empty")
	}
	for _, text := range req.Inputs {
		if text == "" {
			return NewConfigurationError("request.inputs must not hold an empty text")
		}
	}
	if req.Dimensions != nil && outsideCount(*req.Dimensions) {
		return NewConfigurationError(fmt.Sprintf("request.dimensions must be from 1 to %d", maxCount))
	}
	if req.InputType != nil {
		if !hasEmbeddingInputType(kind) {
			return NewConfigurationError("this provider has no field for request.input_type")
		}
		if *req.InputType == "" {
			return NewConfigurationError("request.input_type must not be empty")
		}
	}
	return nil
}

func hasEmbeddingInputType(kind ProviderKind) bool {
	switch kind {
	case ProviderKindOpenRouter, ProviderKindGemini:
		return true
	case ProviderKindOpenAI, ProviderKindOpenAICompatible, ProviderKindAnthropic, ProviderKindSystemOne:
		return false
	}
	return false
}

// classifyOpenAIEmbeddingError is the error of an embeddings answer in OpenAI's dialect. A text too long for the
// model comes first: its type is absent (OpenRouter) or names only a bad request, and its code is absent or the
// number of the status (OpenRouter), so the message decides, OpenRouter's with the provider's.
func classifyOpenAIEmbeddingError(r errorResponse, model string) *LlmProviderError {
	stated := errorObjectOf400(r)
	if r.kind == ProviderKindOpenRouter {
		stated = withProviderMessage(stated)
	}
	code, _ := jsonString(stated, "code")
	errType, _ := jsonString(stated, "type")
	message, _ := jsonString(stated, "message")
	lower := strings.ToLower(message)
	if code == "" && (errType == "" || errType == "invalid_request_error") &&
		(strings.Contains(lower, "maximum input length") || strings.Contains(lower, "maximum context length")) {
		return NewContextExceededError(model)
	}
	return classifyOpenAIDialect(r, model)
}

// classifyGeminiEmbeddingError is the error of a Gemini embeddings answer: a text too long for a model that was
// told not to cut it, then Gemini's errors.
func classifyGeminiEmbeddingError(r errorResponse, model string) *LlmProviderError {
	stated := errorObjectOf400(r)
	status, _ := jsonString(stated, "status")
	message, _ := jsonString(stated, "message")
	if status == "INVALID_ARGUMENT" &&
		strings.Contains(strings.ToLower(message), "exceeds the maximum number of tokens") {
		return NewContextExceededError(model)
	}
	return classifyGeminiError(r, model)
}

// errorObjectOf400 is the error object in the body of a 400, nil when there is none.
func errorObjectOf400(r errorResponse) map[string]any {
	if r.status != http.StatusBadRequest {
		return nil
	}
	val, err := decodeJSONMap(r.body)
	if err != nil {
		return nil
	}
	errObj, _ := jsonMap(val, "error")
	return errObj
}

// openAIEmbeddingBody is the body of OpenAI's dialect; preferences is OpenRouter's provider object.
func openAIEmbeddingBody(
	req EmbeddingRequest, encodingFormat string, preferences any,
) (map[string]any, error) {
	body := map[string]any{
		"model":           req.Model,
		"input":           req.Inputs,
		"encoding_format": encodingFormat,
	}
	if req.Dimensions != nil {
		body["dimensions"] = *req.Dimensions
	}
	if req.InputType != nil {
		body["input_type"] = *req.InputType
	}
	if preferences != nil {
		body["provider"] = preferences
	}
	return withProviderOptions(body, req.ProviderOptions)
}

// geminiEmbeddingBody has one entry per text: several texts as parts of one content come back as one vector.
func geminiEmbeddingBody(req EmbeddingRequest) (map[string]any, error) {
	requests := make([]map[string]any, 0, len(req.Inputs))
	for _, text := range req.Inputs {
		entry := map[string]any{
			"model":              "models/" + req.Model,
			"content":            map[string]any{"parts": []any{map[string]any{"text": text}}},
			"embedContentConfig": map[string]any{"autoTruncate": false},
		}
		// Marked deprecated by Google, but the only place that every embedding model reads.
		if req.InputType != nil {
			entry["taskType"] = *req.InputType
		}
		if req.Dimensions != nil {
			entry["outputDimensionality"] = *req.Dimensions
		}
		entry, err := withProviderOptions(entry, req.ProviderOptions)
		if err != nil {
			return nil, err
		}
		requests = append(requests, entry)
	}
	return map[string]any{"requests": requests}, nil
}

// parseOpenAIEmbeddings reads an answer of OpenAI's dialect.
func parseOpenAIEmbeddings(kind ProviderKind, raw []byte, req EmbeddingRequest) (*EmbeddingResponse, error) {
	list, rest, err := readEmbeddingAnswer(raw, "data")
	if err != nil {
		return nil, err
	}
	if err := refuseUpstreamError(kind, rest, func(r errorResponse) *LlmProviderError {
		return classifyOpenAIEmbeddingError(r, req.Model)
	}); err != nil {
		return nil, err
	}
	vectors, err := vectorsInOrder(list, "embedding", req)
	if err != nil {
		return nil, err
	}
	resp := &EmbeddingResponse{
		Embeddings: vectors,
		Model:      nonEmptyString(rest, "model"),
		Usage:      openAIEmbeddingUsage(rest),
	}
	if kind == ProviderKindOpenRouter {
		if resp.UpstreamRoute, err = parseOpenRouterRoute(rest); err != nil {
			return nil, err
		}
	}
	return resp, nil
}

func parseGeminiEmbeddings(raw []byte, req EmbeddingRequest) (*EmbeddingResponse, error) {
	list, rest, err := readEmbeddingAnswer(raw, "embeddings")
	if err != nil {
		return nil, err
	}
	if err := refuseUpstreamError(ProviderKindGemini, rest, func(r errorResponse) *LlmProviderError {
		return classifyGeminiEmbeddingError(r, req.Model)
	}); err != nil {
		return nil, err
	}
	vectors, err := vectorsInOrder(list, "values", req)
	if err != nil {
		return nil, err
	}
	return &EmbeddingResponse{
		Embeddings: vectors,
		Usage:      geminiEmbeddingUsage(rest),
	}, nil
}

// openAIEmbeddingUsage is the usage of an answer of OpenAI's dialect.
func openAIEmbeddingUsage(answer map[string]any) *EmbeddingUsage {
	return embeddingUsage(answer, "usage", "prompt_tokens")
}

// geminiEmbeddingUsage is the usage of an answer of Gemini.
func geminiEmbeddingUsage(answer map[string]any) *EmbeddingUsage {
	return embeddingUsage(answer, "usageMetadata", "promptTokenCount")
}

// readOpenAIEmbeddingUsage is openAIEmbeddingUsage as an event and a limiter get it.
func readOpenAIEmbeddingUsage(answer map[string]any) *TokenUsage {
	return embedCallUsage(&EmbeddingResponse{Usage: openAIEmbeddingUsage(answer)})
}

// readGeminiEmbeddingUsage is geminiEmbeddingUsage as an event and a limiter get it.
func readGeminiEmbeddingUsage(answer map[string]any) *TokenUsage {
	return embedCallUsage(&EmbeddingResponse{Usage: geminiEmbeddingUsage(answer)})
}

// embeddingUsage is the usage of an answer, nil when the provider reports no count.
func embeddingUsage(answer map[string]any, usageKey, countKey string) *EmbeddingUsage {
	usage, _ := jsonMap(answer, usageKey)
	count, ok := jsonTokenCount(usage, countKey)
	if !ok {
		return nil
	}
	return &EmbeddingUsage{InputTokens: count}
}

// readEmbeddingAnswer returns the answer's list of vectors as it came, so that no value is built for each
// number, and the other fields decoded.
func readEmbeddingAnswer(raw []byte, listKey string) (list json.RawMessage, rest map[string]any, err error) {
	malformed := func(err error) error {
		return NewParseError(fmt.Sprintf("invalid embeddings JSON: %v", err))
	}
	if !rawJSONWellFormed(raw) {
		return nil, nil, malformed(errIllFormedJSON)
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(raw, &fields); err != nil {
		return nil, nil, malformed(err)
	}
	if fields == nil {
		return nil, nil, malformed(fmt.Errorf("expected JSON object"))
	}
	rest = make(map[string]any, len(fields))
	for key, value := range fields {
		if key == listKey {
			list = value
			continue
		}
		if rest[key], err = decodeAnyPreserveNumbers(value); err != nil {
			return nil, nil, malformed(err)
		}
	}
	if err := checkFiniteNumbers(rest); err != nil {
		return nil, nil, malformed(err)
	}
	return list, rest, nil
}

// vectorsInOrder returns the vectors in the order of the texts, or a parse error: a wrong vector cannot be
// told from a right one.
func vectorsInOrder(list json.RawMessage, vectorKey string, req EmbeddingRequest) ([][]float32, error) {
	var entries []map[string]json.RawMessage
	if err := json.Unmarshal(list, &entries); err != nil || entries == nil {
		return nil, NewParseError("the embeddings answer has no list of vectors")
	}
	count := len(req.Inputs)
	if len(entries) != count {
		return nil, NewParseError(fmt.Sprintf("%d vectors for %d texts", len(entries), count))
	}
	indexed := embeddingEntriesIndexed(entries)
	ordered := make([][]float32, count)
	for position, entry := range entries {
		place := uint64(position)
		if indexed {
			index, _ := decodeAnyPreserveNumbers(entry["index"])
			ok := false
			if place, ok = jsonUint64(map[string]any{"index": index}, "index"); !ok {
				place = uint64(count)
			}
		}
		if place >= uint64(count) || ordered[place] != nil {
			return nil, NewParseError("the index values of the vectors are not one for each text")
		}
		vector, err := readVector(entry[vectorKey])
		if err != nil {
			return nil, err
		}
		ordered[place] = vector
	}
	if err := checkEmbeddingVectorLengths(ordered, req.Dimensions); err != nil {
		return nil, err
	}
	return ordered, nil
}

// embeddingEntriesIndexed reports whether any entry of the embeddings answer carries an index, so that
// the index and not the position places each vector.
func embeddingEntriesIndexed(entries []map[string]json.RawMessage) bool {
	for _, entry := range entries {
		if index, ok := entry["index"]; ok && !isJSONNull(index) {
			return true
		}
	}
	return false
}

// checkEmbeddingVectorLengths refuses vectors that are empty or of unequal length, or not of the
// dimensions asked for.
func checkEmbeddingVectorLengths(ordered [][]float32, dimensions *uint32) error {
	length := len(ordered[0])
	if dimensions != nil {
		length = int(*dimensions)
	}
	for _, vector := range ordered {
		if len(vector) == length && length > 0 {
			continue
		}
		if dimensions != nil {
			return NewParseError(fmt.Sprintf("a vector does not have the %d dimensions asked for", length))
		}
		return NewParseError("the vectors are empty or of unequal length")
	}
	return nil
}

// readVector reads one vector: a list of numbers, or base64 of little-endian 32-bit floats.
func readVector(raw json.RawMessage) ([]float32, error) {
	vector := []float32{}
	switch {
	case bytes.HasPrefix(raw, []byte(`"`)):
		var text string
		if err := json.Unmarshal(raw, &text); err != nil {
			return nil, NewParseError("a vector is neither a list of numbers nor a base64 string")
		}
		// The decoder skips line breaks, which the encoding does not allow.
		data, err := base64.StdEncoding.Strict().DecodeString(text)
		if err != nil || len(data)%4 != 0 || strings.ContainsAny(text, "\r\n") {
			return nil, NewParseError("a vector is not base64 that holds whole 32-bit floats")
		}
		vector = make([]float32, len(data)/4)
		for i := range vector {
			vector[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[4*i:]))
		}
	case bytes.HasPrefix(raw, []byte(`[`)):
		var numbers []float64
		// encoding/json reads a null in the list as zero.
		if err := json.Unmarshal(raw, &numbers); err != nil || bytes.Contains(raw, []byte("null")) {
			return nil, NewParseError("a vector holds a value that is not a number")
		}
		vector = make([]float32, len(numbers))
		for i, number := range numbers {
			vector[i] = float32(number)
		}
	default:
		return nil, NewParseError("a vector is neither a list of numbers nor a base64 string")
	}
	for _, number := range vector {
		if math.IsInf(float64(number), 0) || math.IsNaN(float64(number)) {
			return nil, NewParseError("a vector holds a value that is not finite")
		}
	}
	return vector, nil
}
