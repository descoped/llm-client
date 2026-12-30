package llmclient

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"maps"
	"math"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync"
)

// TypeSafe's System One decision protocol (spec §7.6), as TypeSafe, the hosts that serve its protocol and local
// decision servers speak it: POST {base}/v1/systemone for decisions and GET {base}/v1/models for the model list.
// A system_one provider gives out a Decider and no other call interface. OpenRouter's decision route speaks the
// same protocol, so the openrouter decider writes its body and reads its answer here, and the openai decider reads
// its answers with the readers here.

const systemOneDefaultBaseURL = "https://api.typesafe.ai"

// decisionSumTolerance is how far the probabilities of one answer may add up away from 1: servers round each of
// them.
const decisionSumTolerance = 0.02

// overContextPhrases holds the phrases of an error that says the state does not fit the model: TypeSafe's code,
// llama.cpp's 500, Ollama's 400 and DeepInfra's 400 for a decision model, which reads a prompt in one step. They
// are matched on the lowercased text of the error.
var overContextPhrases = []string{
	"max_tokens_exceeded",
	"is too large to process",
	"the prompt is longer than the context length",
	"prompt tokens exceed max_num_batched_tokens",
}

// SystemOneProvider implements system_one: decisions and the model list, no chat.
type SystemOneProvider struct {
	NoCalls
	profile  *ProviderProfile
	authMode ProviderAuthMode
	mu       sync.RWMutex
	// authHeader is the Authorization value, nil on a keyless loopback provider and once closed.
	authHeader *secretBytes
	hasAuth    bool
	closed     bool
	egress     *httpEgress
}

// NewSystemOneProvider builds a system_one provider. It takes an api_key or an oauth_bearer credential, each sent
// as a bearer token, and none only when the profile's base_url is an exact loopback address.
func NewSystemOneProvider(
	profile *ProviderProfile,
	cred *ProviderCredential,
	options ClientOptions,
) (*SystemOneProvider, error) {
	if err := options.validate(); err != nil {
		return nil, err
	}
	if profile == nil || profile.Kind() != ProviderKindSystemOne {
		return nil, NewConfigurationError("NewSystemOneProvider requires ProviderKindSystemOne")
	}
	transport, err := newTransport(options, profile)
	if err != nil {
		return nil, err
	}
	if cred == nil && !profile.AllowsAuthless() {
		return nil, NewConfigurationError(
			"system_one requires an api_key or oauth_bearer credential unless its base_url is a loopback address")
	}
	p := &SystemOneProvider{profile: profile, authMode: AuthModeUnspecified}
	if cred != nil {
		header, err := systemOneAuthorization(cred)
		if err != nil {
			return nil, err
		}
		p.authMode, p.authHeader, p.hasAuth = cred.AuthMode(), newSecretBytes(header), true
	}
	p.egress = newHTTPEgress(options, profile, cred, transport)
	return p, nil
}

// systemOneAuthorization is the Authorization value of a credential: the secret of an api_key or an oauth_bearer
// credential as a bearer token (RFC 6750), in a new slice the provider owns and wipes.
func systemOneAuthorization(cred *ProviderCredential) ([]byte, error) {
	if key, ok := cred.exposeAPIKey(); ok {
		defer clear(key)
		return bearerAuthorization(key), nil
	}
	if token, ok := cred.exposeOAuthBearer(); ok {
		defer clear(token)
		return bearerAuthorization(token), nil
	}
	return nil, NewConfigurationError(fmt.Sprintf(
		"system_one requires an api_key or oauth_bearer credential, got %s", cred.AuthMode()))
}

// Close zeroes the secret header bytes held by this provider and closes idle connections.
func (p *SystemOneProvider) Close() error {
	p.mu.Lock()
	p.closed = true
	if p.authHeader != nil {
		clear(p.authHeader.b)
		p.authHeader = nil
	}
	p.mu.Unlock()
	p.egress.Close()
	return nil
}

func (p *SystemOneProvider) Name() string               { return p.profile.ID() }
func (p *SystemOneProvider) Kind() ProviderKind         { return ProviderKindSystemOne }
func (p *SystemOneProvider) AuthMode() ProviderAuthMode { return p.authMode }

// Decider returns the provider's decisions; it always has them.
func (p *SystemOneProvider) Decider() (Decider, bool) { return systemOneDecider{p}, true }

func (p *SystemOneProvider) String() string {
	if p == nil {
		return "<provider nil>"
	}
	return formatProviderSummary(p.profile, ProviderKindSystemOne, p.authMode)
}

func (p *SystemOneProvider) GoString() string {
	return p.String()
}

func (p *SystemOneProvider) Format(f fmt.State, _ rune) {
	_, _ = f.Write([]byte(p.String()))
}

func (p *SystemOneProvider) LogValue() slog.Value {
	return slog.StringValue(p.String())
}

func (p *SystemOneProvider) MarshalJSON() ([]byte, error) {
	return nil, errors.New("SystemOneProvider cannot be serialized to JSON")
}

func (p *SystemOneProvider) MarshalText() ([]byte, error) {
	return nil, errors.New("SystemOneProvider cannot be serialized to text")
}

func (p *SystemOneProvider) url(path string) string {
	base := systemOneDefaultBaseURL
	if p.profile.BaseURL() != nil {
		base = *p.profile.BaseURL()
	}
	return base + path
}

func (p *SystemOneProvider) checkOpen(ctx context.Context) error {
	if ctx != nil && ctx.Err() != nil {
		return NewCancelledError()
	}
	p.mu.RLock()
	closed := p.closed
	p.mu.RUnlock()
	if closed {
		return NewConfigurationError(errProviderClosed)
	}
	return nil
}

// applyAuth sets Authorization, which a keyless loopback provider does not send.
func (p *SystemOneProvider) applyAuth(req *http.Request) error {
	p.mu.RLock()
	defer p.mu.RUnlock()
	if p.closed || (p.hasAuth && p.authHeader == nil) {
		return NewConfigurationError(errProviderClosed)
	}
	if p.hasAuth {
		req.Header.Set("Authorization", string(p.authHeader.b))
	}
	return nil
}

// ListModels reads TypeSafe's model list, GET /v1/models: a single page of models[].name (spec §7.1).
func (p *SystemOneProvider) ListModels(ctx context.Context) ([]ModelInfo, error) {
	if err := p.checkOpen(ctx); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	return unaryCall(p.egress, ctx, listModelsCall(),
		func(reqCtx context.Context) (*http.Request, error) {
			httpReq, err := http.NewRequestWithContext(reqCtx, http.MethodGet, p.url("/v1/models"), nil)
			if err != nil {
				return nil, NewConfigurationError(fmt.Sprintf("build HTTP request: %v", err))
			}
			if err := p.applyAuth(httpReq); err != nil {
				return nil, err
			}
			return httpReq, nil
		},
		classifySystemOneListError,
		parseSystemOneModels,
		noUsage[[]ModelInfo],
	)
}

func classifySystemOneListError(r errorResponse) *LlmProviderError {
	return classifySystemOneError(r, "")
}

// parseSystemOneModels reads a model list in TypeSafe's shape, models[].name. A description and a release date
// have no field of ModelInfo whose meaning fits, and a list in another shape is parse.
func parseSystemOneModels(raw []byte) ([]ModelInfo, error) {
	page, err := parseModelsPage(ProviderKindSystemOne, "System One", classifySystemOneListError)(raw)
	if err != nil {
		return nil, err
	}
	entries, ok := jsonSlice(page, "models")
	if !ok {
		return nil, NewParseError("models list response missing 'models' array")
	}
	models := make([]ModelInfo, 0, len(entries))
	for _, entry := range entries {
		obj, _ := entry.(map[string]any)
		name, ok := jsonString(obj, "name")
		if !ok || name == "" {
			return nil, NewParseError("models list entry missing non-empty 'name'")
		}
		models = append(models, ModelInfo{ID: name})
	}
	return models, nil
}

// systemOneDecider is what SystemOneProvider.Decider gives out: its calls go through the provider's connection.
type systemOneDecider struct{ p *SystemOneProvider }

// Capabilities is every question type, with definitions, JSON states and refusals, and no states of parts.
func (systemOneDecider) Capabilities() DecisionCapabilities { return systemOneCapabilities() }

// systemOneCapabilities is what the protocol can send: every question type, definitions of yes and no, a JSON
// state and a refusal, and no state made of parts.
func systemOneCapabilities() DecisionCapabilities {
	return DecisionCapabilities{
		QuestionTypes:    NewQuestionTypeSet(AllQuestionTypes()...),
		YesNoDefinitions: true,
		StateJSON:        true,
		StateParts:       false,
		Refusal:          true,
	}
}

func (d systemOneDecider) Decide(ctx context.Context, req DecisionRequest) (*DecisionResponse, error) {
	p := d.p
	if err := p.checkOpen(ctx); err != nil {
		return nil, err
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := CheckDecisionRequest(req, d.Capabilities()); err != nil {
		return nil, err
	}
	body, err := systemOneBody(req, nil)
	if err != nil {
		return nil, err
	}
	return unaryCall(p.egress, ctx, decideCall(req.Model, readDecisionUsage),
		// Built at each attempt, once admitted (spec §6.2.1).
		attemptPost{
			request: req,
			url:     func() (string, error) { return p.url("/v1/systemone"), nil },
			encode:  func() ([]byte, error) { return attemptBody(body, "System One request") },
			headers: func(r *http.Request) error {
				if err := p.applyAuth(r); err != nil {
					return err
				}
				r.Header.Set(headerContentType, "application/json")
				return nil
			},
		}.build,
		func(r errorResponse) *LlmProviderError { return classifySystemOneError(r, req.Model) },
		func(raw []byte) (*DecisionResponse, error) { return parseSystemOneAnswer(req, raw) },
		decideCallUsage,
	)
}

// systemOneBody is the body of POST /v1/systemone (spec §7.6), with the members of questions and of a choice's
// criteria in the order given, and any that ProviderOptions adds after them. provider, when not nil, is
// OpenRouter's preferences object. The request has been checked.
func systemOneBody(req DecisionRequest, provider any) (map[string]any, error) {
	questions := make(map[string]any, len(req.Questions))
	ids := make([]string, 0, len(req.Questions))
	for _, question := range req.Questions {
		wire, err := wireQuestion(question)
		if err != nil {
			return nil, err
		}
		questions[question.QuestionID()] = wire
		ids = append(ids, question.QuestionID())
	}
	state, err := wireState(req.State)
	if err != nil {
		return nil, err
	}
	fields := map[string]any{
		"model":     req.Model,
		"state":     state,
		"questions": questions,
	}
	if provider != nil {
		fields["provider"] = provider
	}
	body, err := withProviderOptions(fields, req.ProviderOptions)
	if err != nil {
		return nil, err
	}
	if merged, ok := body["questions"].(map[string]any); ok {
		orderCriteria(merged, req.Questions)
		body["questions"] = orderedObject{first: ids, members: merged}
	}
	return body, nil
}

// orderCriteria puts the criteria of each choice in merged, the questions of a body, in the order of its options.
func orderCriteria(merged map[string]any, questions []Question) {
	for _, question := range questions {
		choice, isChoice := question.(ChoiceQuestion)
		fields, isObject := merged[choice.ID].(map[string]any)
		if !isChoice || !isObject {
			continue
		}
		if criteria, ok := fields["criteria"].(map[string]any); ok {
			names := make([]string, 0, len(choice.Options))
			for _, option := range choice.Options {
				names = append(names, option.Name)
			}
			fields = maps.Clone(fields)
			fields["criteria"] = orderedObject{first: names, members: criteria}
			merged[choice.ID] = fields
		}
	}
}

// wireState is the state as the wire takes it: the text, or the JSON value. A state of parts was refused with the
// capabilities.
func wireState(state DecisionState) (any, error) {
	switch s := state.(type) {
	case TextState:
		return s.Text, nil
	case JSONState:
		return plainStateValue(s.Value)
	case PartsState:
		return nil, NewInternalError("a state of parts passed the pre-flight of a wire that has no form for it")
	}
	return nil, NewInternalError(fmt.Sprintf("unreachable decision state %T", state))
}

// wireQuestion is a question as the wire takes it, by its type: noul, choice or score.
func wireQuestion(question Question) (map[string]any, error) {
	switch q := question.(type) {
	case YesNoQuestion:
		wire := map[string]any{"type": "noul", "instructions": q.Instructions}
		criteria := map[string]any{}
		if q.TrueMeans != nil {
			criteria["true"] = *q.TrueMeans
		}
		if q.FalseMeans != nil {
			criteria["false"] = *q.FalseMeans
		}
		if len(criteria) > 0 {
			wire["criteria"] = criteria
		}
		return wire, nil
	case ChoiceQuestion:
		criteria := make(map[string]any, len(q.Options))
		for _, option := range q.Options {
			var description any
			if option.Description != nil {
				description = *option.Description
			}
			criteria[option.Name] = description
		}
		return map[string]any{"type": "choice", "instructions": q.Instructions, "criteria": criteria}, nil
	case ScoreQuestion:
		return map[string]any{"type": "score", "instructions": q.Instructions, "criteria": q.Levels}, nil
	}
	return nil, NewInternalError(fmt.Sprintf("unreachable question %T", question))
}

// orderedObject is a JSON object written with the keys of first that it has first, in that order, then the
// others in byte order. JSON gives the members of an object no order (RFC 8259 §4), but the servers of the
// protocol read them in the order written.
type orderedObject struct {
	first   []string
	members map[string]any
}

func (o orderedObject) MarshalJSON() ([]byte, error) {
	keys := make([]string, 0, len(o.members))
	first := make(map[string]struct{}, len(o.first))
	for _, key := range o.first {
		first[key] = struct{}{}
		if _, ok := o.members[key]; ok {
			keys = append(keys, key)
		}
	}
	for _, key := range slices.Sorted(maps.Keys(o.members)) {
		if _, ok := first[key]; !ok {
			keys = append(keys, key)
		}
	}
	var buf bytes.Buffer
	buf.WriteByte('{')
	for i, key := range keys {
		if i > 0 {
			buf.WriteByte(',')
		}
		name, err := marshalJSONNoEscape(key)
		if err != nil {
			return nil, err
		}
		value, err := marshalJSONNoEscape(o.members[key])
		if err != nil {
			return nil, err
		}
		buf.Write(name)
		buf.WriteByte(':')
		buf.Write(value)
	}
	buf.WriteByte('}')
	return buf.Bytes(), nil
}

// parseSystemOneAnswer is the answer to req in the body of a 2xx answer (spec §7.6, "Reading the answer").
func parseSystemOneAnswer(req DecisionRequest, raw []byte) (*DecisionResponse, error) {
	body, err := readSystemOneBody(raw)
	if err != nil {
		return nil, err
	}
	if err := refuseUpstreamError(ProviderKindSystemOne, body, func(r errorResponse) *LlmProviderError {
		return classifySystemOneError(r, req.Model)
	}); err != nil {
		return nil, err
	}
	return readSystemOneDecision(req, body)
}

// readSystemOneBody is the body of a 2xx answer: a JSON object, each key once, nested at most MaxStateDepth
// levels.
func readSystemOneBody(raw []byte) (map[string]any, error) {
	decoded, err := decodeUniqueKeys(raw)
	if err != nil {
		return nil, NewParseError(fmt.Sprintf("invalid decision JSON: %v", err))
	}
	body, ok := decoded.(map[string]any)
	if !ok {
		return nil, NewParseError("the decision answer is not a JSON object")
	}
	return body, nil
}

// readSystemOneDecision is the answer to req in a body readSystemOneBody read. It takes the body over: what no
// field names is left in it as the response's Vendor.
func readSystemOneDecision(req DecisionRequest, body map[string]any) (*DecisionResponse, error) {
	if truncated, _ := body["truncated"].(bool); truncated {
		return nil, NewContextExceededError(req.Model)
	}
	resp := &DecisionResponse{Model: nonEmptyString(body, "model"), Usage: decisionUsage(body)}
	answers, ok := body["answers"].(map[string]any)
	if !ok {
		return nil, NewParseError("the decision answer has no object of answers")
	}
	delete(body, "model")
	delete(body, "usage")
	delete(body, "answers")
	if len(body) > 0 {
		resp.Vendor = body
	}
	asked := make(map[string]struct{}, len(req.Questions))
	for _, question := range req.Questions {
		asked[question.QuestionID()] = struct{}{}
	}
	for _, id := range slices.Sorted(maps.Keys(answers)) {
		if _, ok := asked[id]; !ok {
			return nil, NewParseError(fmt.Sprintf("an answer for %q, which was not asked", id))
		}
	}
	resp.Answers = make([]Answer, 0, len(req.Questions))
	for _, question := range req.Questions {
		id := question.QuestionID()
		found, ok := answers[id]
		if !ok {
			return nil, NewParseError(fmt.Sprintf("no answer to %q", id))
		}
		fields, ok := found.(map[string]any)
		if !ok {
			return nil, NewParseError(fmt.Sprintf("the answer to %q is not an object", id))
		}
		answer, err := systemOneAnswers.read(question, maps.Clone(fields))
		if err != nil {
			return nil, err
		}
		resp.Answers = append(resp.Answers, answer)
	}
	return resp, nil
}

// readDecisionUsage is the usage of an answer as an event and a limiter get it.
func readDecisionUsage(answer map[string]any) *TokenUsage {
	return decideCallUsage(&DecisionResponse{Usage: decisionUsage(answer)})
}

// decisionUsage reads usage.input_tokens, usage.output_tokens and usage.input_tokens_details.cached_tokens as
// token counts (spec §7); nil when there is no input_tokens count. The fields of usage that no count names are
// its Vendor, input_tokens_details among them without cached_tokens when anything else is left in it.
func decisionUsage(body map[string]any) *DecisionUsage {
	usage, _ := jsonMap(body, "usage")
	input, ok := jsonTokenCount(usage, "input_tokens")
	if !ok {
		return nil
	}
	out := &DecisionUsage{InputTokens: input}
	if n, ok := jsonTokenCount(usage, "output_tokens"); ok {
		out.OutputTokens = &n
	}
	vendor := maps.Clone(usage)
	delete(vendor, "input_tokens")
	delete(vendor, "output_tokens")
	delete(vendor, "input_tokens_details")
	if details, ok := jsonMap(usage, "input_tokens_details"); ok {
		if n, ok := jsonTokenCount(details, "cached_tokens"); ok {
			out.CachedInputTokens = &n
		}
		rest := maps.Clone(details)
		delete(rest, "cached_tokens")
		if len(rest) > 0 {
			vendor["input_tokens_details"] = rest
		}
	}
	if len(vendor) > 0 {
		out.Vendor = vendor
	}
	return out
}

// answerReader reads the fields of one answer: each field it takes is removed, and what is left is its vendor.
type answerReader struct {
	id     string
	fields map[string]any
}

func (r answerReader) fail(detail string) error {
	return NewParseError(fmt.Sprintf("the answer to %q: %s", r.id, detail))
}

// take removes a field and returns it; a field whose value is null is absent.
func (r answerReader) take(name string) (any, bool) {
	value, ok := r.fields[name]
	delete(r.fields, name)
	return value, ok && value != nil
}

// probability takes a field that must be a number from 0 to 1, nil when it is absent.
func (r answerReader) probability(name string) (*float64, error) {
	value, ok := r.take(name)
	if !ok {
		return nil, nil
	}
	p, ok := probabilityOf(value)
	if !ok {
		return nil, r.fail(name + " is not a number from 0 to 1")
	}
	return &p, nil
}

// vendor is what is left of the answer, nil when nothing is.
func (r answerReader) vendor() map[string]any {
	if len(r.fields) == 0 {
		return nil
	}
	return r.fields
}

// answerForm is how a wire writes an answer, where System One's and OpenAI's differ.
type answerForm struct {
	// yesNoType is the type of the answer to a yes_no question, and yesNoField the field with its probability.
	yesNoType, yesNoField string
	// legend is whether the answer to a score question gives the levels again as legend.
	legend bool
	// byName reads the probabilities of the options with names, in their order.
	byName func(value any, names []string) ([]float64, error)
	// byLevel reads the probabilities of the levels 0 to count-1, in their order.
	byLevel func(value any, count int) ([]float64, error)
}

// systemOneAnswers is System One's form: probabilities are an object, keyed by option name or level index.
var systemOneAnswers = answerForm{
	yesNoType:  "noul",
	yesNoField: "noul",
	legend:     true,
	byName:     keyedProbabilities,
	byLevel: func(value any, count int) ([]float64, error) {
		indexes := make([]string, count)
		for i := range indexes {
			indexes[i] = strconv.Itoa(i)
		}
		return keyedProbabilities(value, indexes)
	},
}

// read reads one answer, of the question's type or a refusal. It takes the fields over.
func (f answerForm) read(question Question, fields map[string]any) (Answer, error) {
	r := answerReader{id: question.QuestionID(), fields: fields}
	wireType, err := f.wireType(question)
	if err != nil {
		return nil, err
	}
	found, hasType := fields["type"]
	delete(fields, "type")
	switch found {
	case "refusal":
		return RefusedAnswer{ID: r.id, Vendor: r.vendor()}, nil
	case wireType:
	default:
		described := "absent"
		if hasType {
			text, _ := jsonInString(found)
			described = string(text)
		}
		return nil, r.fail(fmt.Sprintf("its type is %s, not %s or refusal", described, wireType))
	}
	confidence, err := r.probability("confidence")
	if err != nil {
		return nil, err
	}
	switch q := question.(type) {
	case YesNoQuestion:
		probability, err := r.probability(f.yesNoField)
		if err != nil {
			return nil, err
		}
		return YesNoAnswer{ID: r.id, Probability: probability, Confidence: confidence, Vendor: r.vendor()}, nil
	case ChoiceQuestion:
		return f.readChoice(r, q, confidence)
	case ScoreQuestion:
		return f.readScore(r, q, confidence)
	}
	return nil, NewInternalError(fmt.Sprintf("unreachable question %T", question))
}

// wireType is the type the wire gives the answer to a question.
func (f answerForm) wireType(question Question) (string, error) {
	switch question.(type) {
	case YesNoQuestion:
		return f.yesNoType, nil
	case ChoiceQuestion:
		return "choice", nil
	case ScoreQuestion:
		return "score", nil
	}
	return "", NewInternalError(fmt.Sprintf("unreachable question %T", question))
}

func (f answerForm) readChoice(r answerReader, q ChoiceQuestion, confidence *float64) (Answer, error) {
	answer := ChoiceAnswer{ID: r.id, Confidence: confidence}
	if value, ok := r.take("choice"); ok {
		name, isText := value.(string)
		if !isText || !slices.ContainsFunc(q.Options, func(o ChoiceOption) bool { return o.Name == name }) {
			return nil, r.fail("choice is not the name of an option")
		}
		answer.Choice = &name
	}
	if value, ok := r.take("probabilities"); ok {
		names := make([]string, 0, len(q.Options))
		for _, option := range q.Options {
			names = append(names, option.Name)
		}
		read, err := f.byName(value, names)
		if err != nil {
			return nil, r.fail(err.Error())
		}
		answer.Probabilities = make([]ChoiceProbability, 0, len(read))
		for i, p := range read {
			answer.Probabilities = append(answer.Probabilities, ChoiceProbability{Name: names[i], Probability: p})
		}
	}
	answer.Vendor = r.vendor()
	return answer, nil
}

func (f answerForm) readScore(r answerReader, q ScoreQuestion, confidence *float64) (Answer, error) {
	answer := ScoreAnswer{ID: r.id, Confidence: confidence}
	if f.legend {
		// The levels again by index: the caller has them.
		delete(r.fields, "legend")
	}
	top := float64(len(q.Levels) - 1)
	if value, ok := r.take("score"); ok {
		score, isNumber := numberOf(value)
		if !isNumber || score < 0 || score > top {
			return nil, r.fail(fmt.Sprintf("score is not a number from 0 to %v", top))
		}
		answer.Score = &score
	}
	if value, ok := r.take("probabilities"); ok {
		read, err := f.byLevel(value, len(q.Levels))
		if err != nil {
			return nil, r.fail(err.Error())
		}
		answer.Probabilities = read
	}
	answer.Vendor = r.vendor()
	return answer, nil
}

// keyedProbabilities reads the probabilities of an object whose keys are exactly keys, in their order, adding up
// to 1 within decisionSumTolerance.
func keyedProbabilities(value any, keys []string) ([]float64, error) {
	object, ok := value.(map[string]any)
	if !ok {
		return nil, errors.New("probabilities is not an object")
	}
	if len(object) != len(keys) {
		return nil, errors.New("probabilities does not have one entry per option or level")
	}
	read := make([]float64, 0, len(keys))
	for _, key := range keys {
		entry, ok := object[key]
		if !ok {
			return nil, fmt.Errorf("probabilities has no entry for %q", key)
		}
		p, ok := probabilityOf(entry)
		if !ok {
			return nil, fmt.Errorf("the probability of %q is not a number from 0 to 1", key)
		}
		read = append(read, p)
	}
	return read, checkAddsUpToOne(read)
}

// checkAddsUpToOne refuses the probabilities of one answer that do not add up to 1 within decisionSumTolerance.
func checkAddsUpToOne(probabilities []float64) error {
	sum := 0.0
	for _, p := range probabilities {
		sum += p
	}
	if math.Abs(sum-1) > decisionSumTolerance {
		return fmt.Errorf("the probabilities add up to %v, not 1", sum)
	}
	return nil
}

// probabilityOf is a JSON number from 0 to 1.
func probabilityOf(value any) (float64, bool) {
	p, ok := numberOf(value)
	return p, ok && p >= 0 && p <= 1
}

// numberOf is a decoded JSON number as a double.
func numberOf(value any) (float64, bool) {
	n, ok := value.(json.Number)
	if !ok {
		return 0, false
	}
	f, err := n.Float64()
	return f, err == nil
}

// decodeUniqueKeys decodes one JSON value with every object's keys checked: a key given twice is an error, so a
// wrong answer is not read as a right one. An object or an array nested more than MaxStateDepth levels deep, the
// value itself counted, is an error as it is entered, so the decoder never descends further. The text must be
// well-formed Unicode, numbers keep their digits and must fit a double, and nothing may follow the value.
func decodeUniqueKeys(raw []byte) (any, error) {
	if !rawJSONWellFormed(raw) {
		return nil, errIllFormedJSON
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	value, err := decodeUniqueValue(dec, MaxStateDepth)
	if err != nil {
		return nil, err
	}
	if _, err := dec.Token(); err != io.EOF {
		return nil, errors.New("unexpected trailing JSON content")
	}
	if err := checkFiniteNumbers(value); err != nil {
		return nil, err
	}
	return value, nil
}

// decodeUniqueValue decodes the next value, whose objects and arrays may nest levelsLeft levels deep.
func decodeUniqueValue(dec *json.Decoder, levelsLeft int) (any, error) {
	token, err := dec.Token()
	if err != nil {
		return nil, err
	}
	delim, isDelim := token.(json.Delim)
	if !isDelim {
		return token, nil
	}
	if (delim == '{' || delim == '[') && levelsLeft == 0 {
		return nil, fmt.Errorf("the body is nested more than %d levels deep", MaxStateDepth)
	}
	switch delim {
	case '{':
		object := map[string]any{}
		for dec.More() {
			key, err := dec.Token()
			if err != nil {
				return nil, err
			}
			name, _ := key.(string)
			if _, seen := object[name]; seen {
				return nil, errors.New("an object holds a key twice")
			}
			if object[name], err = decodeUniqueValue(dec, levelsLeft-1); err != nil {
				return nil, err
			}
		}
		_, err := dec.Token()
		return object, err
	case '[':
		items := []any{}
		for dec.More() {
			item, err := decodeUniqueValue(dec, levelsLeft-1)
			if err != nil {
				return nil, err
			}
			items = append(items, item)
		}
		_, err := dec.Token()
		return items, err
	}
	return nil, fmt.Errorf("unexpected %v", delim)
}

// classifySystemOneError classifies an error answer (spec §7.6, "Errors"), keyed on the protocol and never on a
// model name: an over-context error is context_exceeded whatever its status, except a 402 or a 429.
func classifySystemOneError(r errorResponse, model string) *LlmProviderError {
	text := systemOneErrorText(r.body)
	if err := overContext(r.status, text, model); err != nil {
		return err
	}
	return classifyGenericStatus(r, text)
}

// overContext is context_exceeded when an error of status, 400 or above but not 402 or 429, says in text that the
// state does not fit the model (spec §7.6, System One rule 2), whatever the status says; nil otherwise.
func overContext(status int, text, model string) *LlmProviderError {
	if status < 400 || status == http.StatusPaymentRequired || status == http.StatusTooManyRequests {
		return nil
	}
	lower := strings.ToLower(text)
	for _, phrase := range overContextPhrases {
		if strings.Contains(lower, phrase) {
			return NewContextExceededError(model)
		}
	}
	return nil
}

// systemOneErrorText is the text of an error body, read from the shapes the servers of the protocol send; any
// other body is its own text.
func systemOneErrorText(body []byte) string {
	fields, err := decodeJSONMap(body)
	if err != nil {
		return string(body)
	}
	switch d := fields["detail"].(type) {
	case string:
		return d
	case []any:
		if text, ok := validationText(d); ok {
			return text
		}
	case map[string]any:
		if text, ok := codedMessage(d); ok {
			return text
		}
		if text, err := jsonInString(d); err == nil {
			return string(text)
		}
	}
	errValue := fields["error"]
	if object, ok := errValue.(map[string]any); ok {
		if text, ok := codedMessage(object); ok {
			return text
		}
	}
	if text, ok := codedMessage(fields); ok {
		return text
	}
	if text, ok := errValue.(string); ok {
		return text
	}
	return string(body)
}

// validationText is FastAPI's validation entries: each msg, after its loc joined with "." and ": " when loc is a
// non-empty list of strings and integers, the entries joined with "; ". It is false when no entry has a msg.
func validationText(entries []any) (string, bool) {
	var texts []string
	for _, entry := range entries {
		object, _ := entry.(map[string]any)
		message, ok := jsonString(object, "msg")
		if !ok {
			continue
		}
		if location, ok := validationLocation(object); ok {
			message = location + ": " + message
		}
		texts = append(texts, message)
	}
	return strings.Join(texts, "; "), len(texts) > 0
}

// validationLocation is an entry's loc joined with ".", false unless it is a non-empty list of strings and
// integers.
func validationLocation(entry map[string]any) (string, bool) {
	loc, _ := jsonSlice(entry, "loc")
	if len(loc) == 0 {
		return "", false
	}
	parts := make([]string, 0, len(loc))
	for _, part := range loc {
		switch v := part.(type) {
		case string:
			parts = append(parts, v)
		case json.Number:
			if i, err := v.Int64(); err == nil {
				parts = append(parts, strconv.FormatInt(i, 10))
			} else if u, err := strconv.ParseUint(v.String(), 10, 64); err == nil {
				parts = append(parts, strconv.FormatUint(u, 10))
			} else {
				return "", false
			}
		default:
			return "", false
		}
	}
	return strings.Join(parts, "."), true
}

// codedMessage is an object's message string, after its code, or else its type, and ": " when that is a non-empty
// string.
func codedMessage(object map[string]any) (string, bool) {
	message, ok := jsonString(object, "message")
	if !ok {
		return "", false
	}
	if prefix := nonEmptyString(object, "code"); prefix != nil {
		return *prefix + ": " + message, true
	}
	if prefix := nonEmptyString(object, "type"); prefix != nil {
		return *prefix + ": " + message, true
	}
	return message, true
}
