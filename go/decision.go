package llmclient

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"
)

// Decisions (spec §7.6): typed questions about one state, answered with probabilities. The request and response
// types, the rules a request must keep (CheckDecisionRequest) and the answer a provider kind reads
// (ParseDecision).

const (
	// MaxChoiceOptions is the most options of a choice question: TypeSafe's bound.
	MaxChoiceOptions = 255
	// MaxScoreLevels is the most levels of a score question: TypeSafe's bound.
	MaxScoreLevels = 10
	// MaxStateDepth is the deepest a JSON state may be nested: TypeSafe's bound.
	MaxStateDepth = 64
	// MaxQuestionIDLen is the longest question id, in ASCII characters.
	MaxQuestionIDLen = 64
)

// Decider answers typed questions about one state with probabilities, with the provider's credential, limiter,
// retry policy and observer (spec §7.6). Provider.Decider gives it out; closing the provider ends it.
type Decider interface {
	// Capabilities is what the provider's wire can send, the same for every model.
	Capabilities() DecisionCapabilities
	// Decide asks every question of req about its state in one call, and gives one answer per question in the
	// order asked.
	Decide(ctx context.Context, req DecisionRequest) (*DecisionResponse, error)
}

// DecisionRequest holds questions about one state, asked in one call with Decider.Decide.
type DecisionRequest struct {
	// Model is always the caller's.
	Model string        `json:"model"`
	State DecisionState `json:"state"`
	// Questions are in the order asked; each is answered on its own, about the same state.
	Questions []Question `json:"questions"`
	// ProviderOptions are settings of the provider that the request has no field for, by its own names (spec §7).
	ProviderOptions map[string]any `json:"provider_options,omitempty"`
}

// UnmarshalJSON strictly decodes the JSON form; a refusal is a configuration error (spec §1.5).
func (r *DecisionRequest) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("DecisionRequest", &err)
	raw, err := decodeStrictObject(data, allowedKeys("model", "state", "questions", "provider_options"))
	if err != nil {
		return err
	}
	var out DecisionRequest
	modelRaw, ok := raw["model"]
	if !ok {
		return fmt.Errorf("decision request missing required field \"model\"")
	}
	if out.Model, err = decodeExactString(modelRaw); err != nil {
		return err
	}
	stateRaw, ok := raw["state"]
	if !ok {
		return fmt.Errorf("decision request missing required field \"state\"")
	}
	if out.State, err = UnmarshalDecisionState(stateRaw); err != nil {
		return err
	}
	items, err := decodeOptional[[]json.RawMessage](raw, "questions")
	if err != nil {
		return err
	}
	if items == nil {
		return fmt.Errorf("decision request missing required field \"questions\"")
	}
	out.Questions = make([]Question, 0, len(*items))
	for _, item := range *items {
		question, err := UnmarshalQuestion(item)
		if err != nil {
			return err
		}
		out.Questions = append(out.Questions, question)
	}
	if out.ProviderOptions, err = decodeProviderOptions(raw); err != nil {
		return err
	}
	*r = out
	return nil
}

// MarshalJSON writes the JSON form.
func (r DecisionRequest) MarshalJSON() ([]byte, error) {
	type form DecisionRequest
	r.Questions = listOrEmpty(r.Questions)
	return json.Marshal(form(r))
}

// DecisionState is what the questions are about: a closed sum type (TextState, JSONState, PartsState) sealed by an
// unexported marker method.
type DecisionState interface {
	isDecisionState()
	DecisionStateKind() string
}

// TextState is the state as text.
type TextState struct {
	Text string
}

func (TextState) isDecisionState()          { /* seals the DecisionState union */ }
func (TextState) DecisionStateKind() string { return "text" }

func (s TextState) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind string `json:"kind"`
		Text string `json:"text"`
	}{Kind: "text", Text: s.Text})
}

// JSONState is the state as a JSON object or array: Value is any value encoding/json writes as one.
type JSONState struct {
	Value any
}

func (JSONState) isDecisionState()          { /* seals the DecisionState union */ }
func (JSONState) DecisionStateKind() string { return "json" }

func (s JSONState) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind  string `json:"kind"`
		Value any    `json:"value"`
	}{Kind: "json", Value: s.Value})
}

// PartsState is the state as texts, JSON values and images together, in the order given; an image alone is one
// part. Refused where DecisionCapabilities.StateParts is false.
type PartsState struct {
	Parts []StatePart
}

func (PartsState) isDecisionState()          { /* seals the DecisionState union */ }
func (PartsState) DecisionStateKind() string { return "parts" }

func (s PartsState) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind  string      `json:"kind"`
		Parts []StatePart `json:"parts"`
	}{Kind: "parts", Parts: listOrEmpty(s.Parts)})
}

// StatePart is one part of a PartsState: a closed sum type (TextPart, JSONPart, ImagePart) sealed by an unexported
// marker method.
type StatePart interface {
	isStatePart()
	StatePartKind() string
}

// TextPart is a text in a PartsState.
type TextPart struct {
	Text string
}

func (TextPart) isStatePart()          { /* seals the StatePart union */ }
func (TextPart) StatePartKind() string { return "text" }

func (p TextPart) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind string `json:"kind"`
		Text string `json:"text"`
	}{Kind: "text", Text: p.Text})
}

// JSONPart is a JSON object or array in a PartsState: Value is any value encoding/json writes as one.
type JSONPart struct {
	Value any
}

func (JSONPart) isStatePart()          { /* seals the StatePart union */ }
func (JSONPart) StatePartKind() string { return "json" }

func (p JSONPart) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind  string `json:"kind"`
		Value any    `json:"value"`
	}{Kind: "json", Value: p.Value})
}

// ImagePart is an image in a PartsState, as its bytes or by its address.
type ImagePart struct {
	Source MediaSource
}

func (ImagePart) isStatePart()          { /* seals the StatePart union */ }
func (ImagePart) StatePartKind() string { return "image" }

func (p ImagePart) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind   string      `json:"kind"`
		Source MediaSource `json:"source"`
	}{Kind: "image", Source: p.Source})
}

// UnmarshalDecisionState strictly decodes a tagged DecisionState JSON object, its parts too; numbers of a JSON
// value keep their digits.
func UnmarshalDecisionState(data []byte) (DecisionState, error) {
	kind, raw, err := decodeTaggedObject(data)
	if err != nil {
		return nil, err
	}
	switch kind {
	case "text":
		text, err := unmarshalStateText(raw, "text state")
		if err != nil {
			return nil, err
		}
		return TextState{Text: text}, nil
	case "json":
		value, err := unmarshalStateValue(raw, "json state")
		if err != nil {
			return nil, err
		}
		return JSONState{Value: value}, nil
	case "parts":
		return unmarshalPartsState(raw)
	default:
		return nil, fmt.Errorf("unknown decision state kind %q", kind)
	}
}

func unmarshalPartsState(raw map[string]json.RawMessage) (DecisionState, error) {
	if err := checkAllowedKeys(raw, allowedKeys("kind", "parts")); err != nil {
		return nil, err
	}
	items, err := decodeOptional[[]json.RawMessage](raw, "parts")
	if err != nil {
		return nil, err
	}
	if items == nil {
		return nil, fmt.Errorf("parts state missing required field \"parts\"")
	}
	parts := make([]StatePart, 0, len(*items))
	for _, item := range *items {
		part, err := unmarshalStatePart(item)
		if err != nil {
			return nil, err
		}
		parts = append(parts, part)
	}
	return PartsState{Parts: parts}, nil
}

func unmarshalStatePart(data []byte) (StatePart, error) {
	kind, raw, err := decodeTaggedObject(data)
	if err != nil {
		return nil, err
	}
	switch kind {
	case "text":
		text, err := unmarshalStateText(raw, "text part")
		if err != nil {
			return nil, err
		}
		return TextPart{Text: text}, nil
	case "json":
		value, err := unmarshalStateValue(raw, "json part")
		if err != nil {
			return nil, err
		}
		return JSONPart{Value: value}, nil
	case "image":
		if err := checkAllowedKeys(raw, allowedKeys("kind", "source")); err != nil {
			return nil, err
		}
		sourceRaw, ok := raw["source"]
		if !ok {
			return nil, fmt.Errorf("image part missing required field \"source\"")
		}
		source, err := UnmarshalMediaSource(sourceRaw)
		if err != nil {
			return nil, err
		}
		return ImagePart{Source: source}, nil
	default:
		return nil, fmt.Errorf("unknown state part kind %q", kind)
	}
}

// unmarshalStateText decodes the fields of a text state or a text part; what names it in the error.
func unmarshalStateText(raw map[string]json.RawMessage, what string) (string, error) {
	if err := checkAllowedKeys(raw, allowedKeys("kind", "text")); err != nil {
		return "", err
	}
	textRaw, ok := raw["text"]
	if !ok {
		return "", fmt.Errorf("%s missing required field \"text\"", what)
	}
	return decodeExactString(textRaw)
}

// unmarshalStateValue decodes the fields of a JSON state or a JSON part; what names it in the error.
func unmarshalStateValue(raw map[string]json.RawMessage, what string) (any, error) {
	if err := checkAllowedKeys(raw, allowedKeys("kind", "value")); err != nil {
		return nil, err
	}
	valueRaw, ok := raw["value"]
	if !ok {
		return nil, fmt.Errorf("%s missing required field \"value\"", what)
	}
	return decodeAnyPreserveNumbers(valueRaw)
}

// QuestionType is the closed vocabulary of the kinds of Question.
type QuestionType string

const (
	QuestionTypeYesNo  QuestionType = "yes_no"
	QuestionTypeChoice QuestionType = "choice"
	QuestionTypeScore  QuestionType = "score"
)

// AllQuestionTypes returns all 3 closed QuestionType variants.
func AllQuestionTypes() []QuestionType {
	return []QuestionType{QuestionTypeYesNo, QuestionTypeChoice, QuestionTypeScore}
}

func (t QuestionType) IsValid() bool {
	switch t {
	case QuestionTypeYesNo, QuestionTypeChoice, QuestionTypeScore:
		return true
	}
	return false
}

func (t *QuestionType) UnmarshalJSON(data []byte) error {
	s, err := decodeExactString(data)
	if err != nil {
		return err
	}
	v := QuestionType(s)
	if !v.IsValid() {
		return fmt.Errorf("unknown question type %q", s)
	}
	*t = v
	return nil
}

// QuestionTypeSet is a value-type set of QuestionType values; its JSON form is a sorted list.
type QuestionTypeSet map[QuestionType]struct{}

func NewQuestionTypeSet(types ...QuestionType) QuestionTypeSet {
	s := make(QuestionTypeSet, len(types))
	for _, t := range types {
		s[t] = struct{}{}
	}
	return s
}

func (s QuestionTypeSet) Has(t QuestionType) bool {
	_, ok := s[t]
	return ok
}

func (s QuestionTypeSet) Sorted() []QuestionType {
	return slices.Sorted(maps.Keys(s))
}

func (s QuestionTypeSet) MarshalJSON() ([]byte, error) {
	return json.Marshal(s.Sorted())
}

func (s *QuestionTypeSet) UnmarshalJSON(data []byte) error {
	var types []QuestionType
	if isJSONNull(data) {
		return fmt.Errorf("question types must be an array, got null")
	}
	if err := json.Unmarshal(data, &types); err != nil {
		return err
	}
	*s = NewQuestionTypeSet(types...)
	return nil
}

// Question is one question about the state: a closed sum type (YesNoQuestion, ChoiceQuestion, ScoreQuestion)
// sealed by an unexported marker method. Its id is the name its answer comes back under; its instructions are the
// question, or the statement it asks about.
type Question interface {
	isQuestion()
	QuestionType() QuestionType
	QuestionID() string
}

// YesNoQuestion asks for the probability that the answer is yes, or that the statement is true. TrueMeans and
// FalseMeans say what a yes and a no mean, where the line between them is fine.
type YesNoQuestion struct {
	ID           string
	Instructions string
	TrueMeans    *string
	FalseMeans   *string
}

func (YesNoQuestion) isQuestion()                { /* seals the Question union */ }
func (YesNoQuestion) QuestionType() QuestionType { return QuestionTypeYesNo }
func (q YesNoQuestion) QuestionID() string       { return q.ID }

func (q YesNoQuestion) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind         string  `json:"kind"`
		ID           string  `json:"id"`
		Instructions string  `json:"instructions"`
		TrueMeans    *string `json:"true_means,omitempty"`
		FalseMeans   *string `json:"false_means,omitempty"`
	}{Kind: "yes_no", ID: q.ID, Instructions: q.Instructions, TrueMeans: q.TrueMeans, FalseMeans: q.FalseMeans})
}

// ChoiceQuestion asks which of the options fits. Their order is kept: it can change the answer.
type ChoiceQuestion struct {
	ID           string
	Instructions string
	Options      []ChoiceOption
}

func (ChoiceQuestion) isQuestion()                { /* seals the Question union */ }
func (ChoiceQuestion) QuestionType() QuestionType { return QuestionTypeChoice }
func (q ChoiceQuestion) QuestionID() string       { return q.ID }

func (q ChoiceQuestion) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind         string         `json:"kind"`
		ID           string         `json:"id"`
		Instructions string         `json:"instructions"`
		Options      []ChoiceOption `json:"options"`
	}{Kind: "choice", ID: q.ID, Instructions: q.Instructions, Options: listOrEmpty(q.Options)})
}

// ScoreQuestion asks for a level on a scale, lowest first. A level is known by its index, 0 to len(Levels)-1.
type ScoreQuestion struct {
	ID           string
	Instructions string
	Levels       []string
}

func (ScoreQuestion) isQuestion()                { /* seals the Question union */ }
func (ScoreQuestion) QuestionType() QuestionType { return QuestionTypeScore }
func (q ScoreQuestion) QuestionID() string       { return q.ID }

func (q ScoreQuestion) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind         string   `json:"kind"`
		ID           string   `json:"id"`
		Instructions string   `json:"instructions"`
		Levels       []string `json:"levels"`
	}{Kind: "score", ID: q.ID, Instructions: q.Instructions, Levels: listOrEmpty(q.Levels)})
}

// ChoiceOption is an option of a choice question.
type ChoiceOption struct {
	Name        string  `json:"name"`
	Description *string `json:"description,omitempty"`
}

func (o *ChoiceOption) UnmarshalJSON(data []byte) error {
	raw, err := decodeStrictObject(data, allowedKeys("name", "description"))
	if err != nil {
		return err
	}
	nameRaw, ok := raw["name"]
	if !ok {
		return fmt.Errorf("choice option missing required field \"name\"")
	}
	var out ChoiceOption
	if out.Name, err = decodeExactString(nameRaw); err != nil {
		return err
	}
	if out.Description, err = decodeOptionalString(raw, "description"); err != nil {
		return err
	}
	*o = out
	return nil
}

// UnmarshalQuestion strictly decodes a tagged Question JSON object.
func UnmarshalQuestion(data []byte) (Question, error) {
	kind, raw, err := decodeTaggedObject(data)
	if err != nil {
		return nil, err
	}
	switch kind {
	case "yes_no":
		return unmarshalYesNoQuestion(raw)
	case "choice":
		return unmarshalChoiceQuestion(raw)
	case "score":
		return unmarshalScoreQuestion(raw)
	default:
		return nil, fmt.Errorf("unknown question kind %q", kind)
	}
}

// questionHead decodes the fields every question has, id and instructions, after refusing a key outside keys.
func questionHead(raw map[string]json.RawMessage, kind string, keys ...string) (id, instructions string, err error) {
	if err := checkAllowedKeys(raw, allowedKeys(append([]string{"kind", "id", "instructions"}, keys...)...)); err != nil {
		return "", "", err
	}
	for _, field := range []struct {
		name string
		out  *string
	}{{"id", &id}, {"instructions", &instructions}} {
		value, ok := raw[field.name]
		if !ok {
			return "", "", fmt.Errorf("%s question missing required field %q", kind, field.name)
		}
		if *field.out, err = decodeExactString(value); err != nil {
			return "", "", err
		}
	}
	return id, instructions, nil
}

func unmarshalYesNoQuestion(raw map[string]json.RawMessage) (Question, error) {
	id, instructions, err := questionHead(raw, "yes_no", "true_means", "false_means")
	if err != nil {
		return nil, err
	}
	q := YesNoQuestion{ID: id, Instructions: instructions}
	if q.TrueMeans, err = decodeOptionalString(raw, "true_means"); err != nil {
		return nil, err
	}
	if q.FalseMeans, err = decodeOptionalString(raw, "false_means"); err != nil {
		return nil, err
	}
	return q, nil
}

func unmarshalChoiceQuestion(raw map[string]json.RawMessage) (Question, error) {
	id, instructions, err := questionHead(raw, "choice", "options")
	if err != nil {
		return nil, err
	}
	options, err := decodeOptional[[]ChoiceOption](raw, "options")
	if err != nil {
		return nil, err
	}
	if options == nil {
		return nil, fmt.Errorf("choice question missing required field \"options\"")
	}
	return ChoiceQuestion{ID: id, Instructions: instructions, Options: *options}, nil
}

func unmarshalScoreQuestion(raw map[string]json.RawMessage) (Question, error) {
	id, instructions, err := questionHead(raw, "score", "levels")
	if err != nil {
		return nil, err
	}
	levels, err := decodeOptionalStrings(raw, "levels")
	if err != nil {
		return nil, err
	}
	if levels == nil {
		return nil, fmt.Errorf("score question missing required field \"levels\"")
	}
	return ScoreQuestion{ID: id, Instructions: instructions, Levels: levels}, nil
}

// DecisionCapabilities is what a provider's wire can send. The provider kind decides it, never a model name.
type DecisionCapabilities struct {
	// QuestionTypes are the kinds of question the wire has a form for.
	QuestionTypes QuestionTypeSet `json:"question_types"`
	// YesNoDefinitions is whether a yes/no question can carry TrueMeans and FalseMeans.
	YesNoDefinitions bool `json:"yes_no_definitions"`
	// StateJSON is whether a JSON state is sent as JSON; false means as its JSON text.
	StateJSON bool `json:"state_json"`
	// StateParts is whether the wire has a form for a state of parts; false means such a state is refused.
	StateParts bool `json:"state_parts"`
	// Refusal is whether the wire can answer a question with a refusal.
	Refusal bool `json:"refusal"`
}

func (c *DecisionCapabilities) UnmarshalJSON(data []byte) error {
	names := []string{"question_types", "yes_no_definitions", "state_json", "state_parts", "refusal"}
	raw, err := decodeStrictObject(data, allowedKeys(names...))
	if err != nil {
		return err
	}
	for _, name := range names {
		if _, ok := raw[name]; !ok {
			return fmt.Errorf("decision capabilities missing required field %q", name)
		}
	}
	var out DecisionCapabilities
	if err := json.Unmarshal(raw["question_types"], &out.QuestionTypes); err != nil {
		return err
	}
	for name, flag := range map[string]*bool{
		"yes_no_definitions": &out.YesNoDefinitions,
		"state_json":         &out.StateJSON,
		"state_parts":        &out.StateParts,
		"refusal":            &out.Refusal,
	} {
		if isJSONNull(raw[name]) {
			return fmt.Errorf("field %q must be a boolean, got null", name)
		}
		if err := json.Unmarshal(raw[name], flag); err != nil {
			return fmt.Errorf("field %q: %w", name, err)
		}
	}
	*c = out
	return nil
}

// DecisionResponse holds the answers to a DecisionRequest, one per question in the order asked.
type DecisionResponse struct {
	// Model is the model the provider names in its answer, nil when it names none. It may be a version of the
	// model asked for.
	Model   *string  `json:"model,omitempty"`
	Answers []Answer `json:"answers"`
	// Usage is what the provider counted, nil when it reports no input tokens.
	Usage *DecisionUsage `json:"usage,omitempty"`
	// UpstreamRoute is OpenRouter's settled cost and receipt, read as on its chat; only the openrouter decider
	// fills it.
	UpstreamRoute *UpstreamRoute `json:"upstream_route,omitempty"`
	// Vendor holds the fields of the answer's body that no field here names, as received; numbers keep their
	// digits. Empty when there are none.
	Vendor map[string]any `json:"vendor,omitempty"`
}

// MarshalJSON writes the JSON form.
func (r DecisionResponse) MarshalJSON() ([]byte, error) {
	type form DecisionResponse
	r.Answers = listOrEmpty(r.Answers)
	return json.Marshal(form(r))
}

// UnmarshalJSON strictly decodes the JSON form; a refusal is a configuration error (spec §1.5).
func (r *DecisionResponse) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("DecisionResponse", &err)
	raw, err := decodeStrictObject(data, allowedKeys("model", "answers", "usage", "upstream_route", "vendor"))
	if err != nil {
		return err
	}
	var out DecisionResponse
	if out.Model, err = decodeOptionalString(raw, "model"); err != nil {
		return err
	}
	items, err := decodeRequired[[]json.RawMessage](raw, "answers")
	if err != nil {
		return err
	}
	out.Answers = make([]Answer, 0, len(items))
	for _, item := range items {
		answer, err := UnmarshalAnswer(item)
		if err != nil {
			return err
		}
		out.Answers = append(out.Answers, answer)
	}
	if out.Usage, err = decodeOptional[DecisionUsage](raw, "usage"); err != nil {
		return err
	}
	if out.UpstreamRoute, err = decodeOptional[UpstreamRoute](raw, "upstream_route"); err != nil {
		return err
	}
	if out.Vendor, err = decodeOptionalObject(raw, "vendor"); err != nil {
		return err
	}
	*r = out
	return nil
}

// Answer returns the answer to the question id, or false when there is none.
func (r DecisionResponse) Answer(id string) (Answer, bool) {
	for _, answer := range r.Answers {
		if answer.AnswerID() == id {
			return answer, true
		}
	}
	return nil, false
}

// DecisionUsage is what the provider counted. A count it does not report is nil, never zero in its place.
type DecisionUsage struct {
	InputTokens       uint64  `json:"input_tokens"`
	OutputTokens      *uint64 `json:"output_tokens,omitempty"`
	CachedInputTokens *uint64 `json:"cached_input_tokens,omitempty"`
	// Vendor holds the fields of the provider's usage that no count here names, as received (a cost, for one);
	// numbers keep their digits. Empty when there are none.
	Vendor map[string]any `json:"vendor,omitempty"`
}

// UnmarshalJSON strictly decodes the JSON form; a refusal is a configuration error (spec §1.5).
func (u *DecisionUsage) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("DecisionUsage", &err)
	raw, err := decodeStrictObject(data, allowedKeys("input_tokens", "output_tokens", "cached_input_tokens", "vendor"))
	if err != nil {
		return err
	}
	var out DecisionUsage
	if out.InputTokens, err = decodeInteger(raw, "input_tokens"); err != nil {
		return err
	}
	if out.OutputTokens, err = decodeOptionalInteger(raw, "output_tokens"); err != nil {
		return err
	}
	if out.CachedInputTokens, err = decodeOptionalInteger(raw, "cached_input_tokens"); err != nil {
		return err
	}
	if out.Vendor, err = decodeOptionalObject(raw, "vendor"); err != nil {
		return err
	}
	*u = out
	return nil
}

// decideCallUsage is the usage of a Decide call as an event and a limiter get it (spec §6.5), nil without a usage.
func decideCallUsage(resp *DecisionResponse) *TokenUsage {
	if resp.Usage == nil {
		return nil
	}
	return cloneUsage(&TokenUsage{
		InputTokens:  &resp.Usage.InputTokens,
		OutputTokens: resp.Usage.OutputTokens,
		CachedTokens: resp.Usage.CachedInputTokens,
	})
}

// Answer is the provider's answer to one question: a closed sum type (YesNoAnswer, ChoiceAnswer, ScoreAnswer,
// RefusedAnswer) sealed by an unexported marker method. Every field is what the provider sent, nil when it sent
// none: llm-client computes no probability, pick, score or confidence. Vendor holds the fields of the answer that
// no field of the variant names, as received.
type Answer interface {
	isAnswer()
	AnswerID() string
	AnswerVendor() map[string]any
}

// YesNoAnswer is the probability of yes, from 0 to 1, and the provider's confidence.
type YesNoAnswer struct {
	ID          string
	Probability *float64
	Confidence  *float64
	Vendor      map[string]any
}

func (YesNoAnswer) isAnswer()                      { /* seals the Answer union */ }
func (a YesNoAnswer) AnswerID() string             { return a.ID }
func (a YesNoAnswer) AnswerVendor() map[string]any { return a.Vendor }

func (a YesNoAnswer) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind        string         `json:"kind"`
		ID          string         `json:"id"`
		Probability *float64       `json:"probability,omitempty"`
		Confidence  *float64       `json:"confidence,omitempty"`
		Vendor      map[string]any `json:"vendor,omitempty"`
	}{Kind: "yes_no", ID: a.ID, Probability: a.Probability, Confidence: a.Confidence, Vendor: a.Vendor})
}

// ChoiceAnswer is the option the provider picks, the probability of each option in the order of the question's
// options, and the provider's confidence.
type ChoiceAnswer struct {
	ID            string
	Choice        *string
	Probabilities []ChoiceProbability
	Confidence    *float64
	Vendor        map[string]any
}

func (ChoiceAnswer) isAnswer()                      { /* seals the Answer union */ }
func (a ChoiceAnswer) AnswerID() string             { return a.ID }
func (a ChoiceAnswer) AnswerVendor() map[string]any { return a.Vendor }

func (a ChoiceAnswer) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind          string              `json:"kind"`
		ID            string              `json:"id"`
		Choice        *string             `json:"choice,omitempty"`
		Probabilities []ChoiceProbability `json:"probabilities,omitzero"`
		Confidence    *float64            `json:"confidence,omitempty"`
		Vendor        map[string]any      `json:"vendor,omitempty"`
	}{Kind: "choice", ID: a.ID, Choice: a.Choice, Probabilities: a.Probabilities, Confidence: a.Confidence,
		Vendor: a.Vendor})
}

// ChoiceProbability is the probability of one option of a choice question.
type ChoiceProbability struct {
	Name        string  `json:"name"`
	Probability float64 `json:"probability"`
}

// UnmarshalJSON strictly decodes the JSON form; a refusal is a configuration error (spec §1.5).
func (p *ChoiceProbability) UnmarshalJSON(data []byte) (err error) {
	defer refuseAsConfiguration("ChoiceProbability", &err)
	raw, err := decodeStrictObject(data, allowedKeys("name", "probability"))
	if err != nil {
		return err
	}
	var out ChoiceProbability
	if out.Name, err = decodeRequired[string](raw, "name"); err != nil {
		return err
	}
	if out.Probability, err = decodeRequired[float64](raw, "probability"); err != nil {
		return err
	}
	*p = out
	return nil
}

// ScoreAnswer is the provider's score, from 0 to the last level's index and possibly between two levels, the
// probability of each level in the order of the question's levels, and the provider's confidence.
type ScoreAnswer struct {
	ID            string
	Score         *float64
	Probabilities []float64
	Confidence    *float64
	Vendor        map[string]any
}

func (ScoreAnswer) isAnswer()                      { /* seals the Answer union */ }
func (a ScoreAnswer) AnswerID() string             { return a.ID }
func (a ScoreAnswer) AnswerVendor() map[string]any { return a.Vendor }

func (a ScoreAnswer) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind          string         `json:"kind"`
		ID            string         `json:"id"`
		Score         *float64       `json:"score,omitempty"`
		Probabilities []float64      `json:"probabilities,omitzero"`
		Confidence    *float64       `json:"confidence,omitempty"`
		Vendor        map[string]any `json:"vendor,omitempty"`
	}{Kind: "score", ID: a.ID, Score: a.Score, Probabilities: a.Probabilities, Confidence: a.Confidence,
		Vendor: a.Vendor})
}

// RefusedAnswer is a question the provider declined. The others may still be answered.
type RefusedAnswer struct {
	ID     string
	Vendor map[string]any
}

func (RefusedAnswer) isAnswer()                      { /* seals the Answer union */ }
func (a RefusedAnswer) AnswerID() string             { return a.ID }
func (a RefusedAnswer) AnswerVendor() map[string]any { return a.Vendor }

func (a RefusedAnswer) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Kind   string         `json:"kind"`
		ID     string         `json:"id"`
		Vendor map[string]any `json:"vendor,omitempty"`
	}{Kind: "refused", ID: a.ID, Vendor: a.Vendor})
}

// UnmarshalAnswer strictly decodes a tagged Answer JSON object; a refusal is a configuration error (spec §1.5).
func UnmarshalAnswer(data []byte) (answer Answer, err error) {
	defer refuseAsConfiguration("Answer", &err)
	kind, raw, err := decodeTaggedObject(data)
	if err != nil {
		return nil, err
	}
	switch kind {
	case "yes_no":
		return unmarshalYesNoAnswer(raw)
	case "choice":
		return unmarshalChoiceAnswer(raw)
	case "score":
		return unmarshalScoreAnswer(raw)
	case "refused":
		id, vendor, err := answerHead(raw)
		if err != nil {
			return nil, err
		}
		return RefusedAnswer{ID: id, Vendor: vendor}, nil
	default:
		return nil, fmt.Errorf("unknown answer kind %q", kind)
	}
}

// answerHead decodes the fields every answer has, id and vendor, after refusing a key outside keys.
func answerHead(raw map[string]json.RawMessage, keys ...string) (id string, vendor map[string]any, err error) {
	if err := checkAllowedKeys(raw, allowedKeys(append([]string{"kind", "id", "vendor"}, keys...)...)); err != nil {
		return "", nil, err
	}
	if id, err = decodeRequired[string](raw, "id"); err != nil {
		return "", nil, err
	}
	vendor, err = decodeOptionalObject(raw, "vendor")
	return id, vendor, err
}

func unmarshalYesNoAnswer(raw map[string]json.RawMessage) (Answer, error) {
	id, vendor, err := answerHead(raw, "probability", "confidence")
	if err != nil {
		return nil, err
	}
	a := YesNoAnswer{ID: id, Vendor: vendor}
	if a.Probability, err = decodeOptional[float64](raw, "probability"); err != nil {
		return nil, err
	}
	if a.Confidence, err = decodeOptional[float64](raw, "confidence"); err != nil {
		return nil, err
	}
	return a, nil
}

func unmarshalChoiceAnswer(raw map[string]json.RawMessage) (Answer, error) {
	id, vendor, err := answerHead(raw, "choice", "probabilities", "confidence")
	if err != nil {
		return nil, err
	}
	a := ChoiceAnswer{ID: id, Vendor: vendor}
	if a.Choice, err = decodeOptionalString(raw, "choice"); err != nil {
		return nil, err
	}
	probabilities, err := decodeOptional[[]ChoiceProbability](raw, "probabilities")
	if err != nil {
		return nil, err
	}
	if probabilities != nil {
		a.Probabilities = *probabilities
	}
	if a.Confidence, err = decodeOptional[float64](raw, "confidence"); err != nil {
		return nil, err
	}
	return a, nil
}

func unmarshalScoreAnswer(raw map[string]json.RawMessage) (Answer, error) {
	id, vendor, err := answerHead(raw, "score", "probabilities", "confidence")
	if err != nil {
		return nil, err
	}
	a := ScoreAnswer{ID: id, Vendor: vendor}
	if a.Score, err = decodeOptional[float64](raw, "score"); err != nil {
		return nil, err
	}
	if a.Probabilities, err = decodeOptionalNumbers(raw, "probabilities"); err != nil {
		return nil, err
	}
	if a.Confidence, err = decodeOptional[float64](raw, "confidence"); err != nil {
		return nil, err
	}
	return a, nil
}

// CheckDecisionRequest runs the rules of a decision request, steps 1 to 4 of its pre-flight (spec §7.6): a break,
// or a question or a state capabilities cannot send, is configuration. Go only: a nil or pointer State, StatePart,
// MediaSource or Question, and JSON in a state that encoding/json cannot write, are refused in the step that reads
// them.
func CheckDecisionRequest(req DecisionRequest, capabilities DecisionCapabilities) error {
	if isBlank(req.Model) {
		return NewConfigurationError("request.model must not be empty")
	}
	if err := checkDecisionState(req.State); err != nil {
		return err
	}
	if len(req.Questions) == 0 {
		return NewConfigurationError("request.questions must not be empty")
	}
	ids := make(map[string]struct{}, len(req.Questions))
	for _, question := range req.Questions {
		if err := checkQuestion(question); err != nil {
			return err
		}
		id := question.QuestionID()
		if _, seen := ids[id]; seen {
			return NewConfigurationError(fmt.Sprintf("two questions have the id %q", id))
		}
		ids[id] = struct{}{}
	}
	for _, question := range req.Questions {
		kind := question.QuestionType()
		if !capabilities.QuestionTypes.Has(kind) {
			return NewConfigurationError(fmt.Sprintf("this decider has no %s questions", kind))
		}
		if q, ok := question.(YesNoQuestion); ok && (q.TrueMeans != nil || q.FalseMeans != nil) &&
			!capabilities.YesNoDefinitions {
			return NewConfigurationError("this decider has no definitions for a yes/no question")
		}
	}
	if _, ok := req.State.(PartsState); ok && !capabilities.StateParts {
		return NewConfigurationError("this decider has no state made of parts")
	}
	return nil
}

// checkDecisionState runs the rules of a state, whatever the decider can send.
func checkDecisionState(state DecisionState) error {
	if state == nil || isPointerVariant(state) {
		return NewConfigurationError("request.state must be a DecisionState value, not nil or a pointer")
	}
	switch s := state.(type) {
	case TextState:
		return checkStateText(s.Text, "a text state")
	case JSONState:
		return checkStateValue(s.Value, "a JSON state")
	case PartsState:
		if len(s.Parts) == 0 {
			return NewConfigurationError("a state of parts must have at least one part")
		}
		for _, part := range s.Parts {
			if err := checkStatePart(part); err != nil {
				return err
			}
		}
		return nil
	}
	return NewConfigurationError(fmt.Sprintf("unknown decision state %T", state))
}

func checkStatePart(part StatePart) error {
	if part == nil || isPointerVariant(part) {
		return NewConfigurationError("the parts of a state must be StatePart values, not nil or pointers")
	}
	switch p := part.(type) {
	case TextPart:
		return checkStateText(p.Text, "a text part of the state")
	case JSONPart:
		return checkStateValue(p.Value, "a JSON part of the state")
	case ImagePart:
		if err := checkSourceValue(p.Source); err != nil {
			return err
		}
		switch source := p.Source.(type) {
		case Base64Source:
			return checkImageType(source.MediaType)
		case URLSource:
			return nil
		}
		return NewConfigurationError(fmt.Sprintf("unknown media source %T", p.Source))
	}
	return NewConfigurationError(fmt.Sprintf("unknown state part %T", part))
}

// checkStateText refuses a blank text; what names it in the error.
func checkStateText(text, what string) error {
	if isBlank(text) {
		return NewConfigurationError(what + " must not be empty")
	}
	return nil
}

// checkStateValue refuses a JSON value that is not an object or an array, holds a number that is not finite, or is
// nested more than MaxStateDepth levels deep; what names it in the error.
func checkStateValue(value any, what string) error {
	plain, err := plainStateValue(value)
	if err != nil {
		return err
	}
	switch plain.(type) {
	case map[string]any, []any:
	default:
		return NewConfigurationError(what + " must be an object or an array")
	}
	if depthExceeds(plain, MaxStateDepth) {
		return NewConfigurationError(fmt.Sprintf("%s must not be nested more than %d levels deep", what, MaxStateDepth))
	}
	return nil
}

// plainStateValue is the value of a JSON state or a JSON part as plain JSON (maps, slices, json.Number, strings,
// booleans and nil): what encoding/json writes of it, read back with its numbers kept. A value it cannot write, such
// as NaN, and a number no double holds are refused.
func plainStateValue(value any) (any, error) {
	plain, err := asPlainJSON(value)
	if err == nil {
		err = checkFiniteNumbers(plain)
	}
	if err != nil {
		return nil, NewConfigurationError("JSON in a state must hold only JSON values with finite numbers")
	}
	return plain, nil
}

// checkQuestion runs the rules of one question, on its own.
func checkQuestion(question Question) error {
	if question == nil || isPointerVariant(question) {
		return NewConfigurationError("request.questions must be Question values, not nil or pointers")
	}
	id := question.QuestionID()
	if !isValidQuestionID(id) {
		return NewConfigurationError(fmt.Sprintf(
			"question id %q must be 1 to %d of A-Z, a-z, 0-9, _ and -", id, MaxQuestionIDLen))
	}
	switch q := question.(type) {
	case YesNoQuestion:
		if isBlank(q.Instructions) {
			return errNoInstructions(id)
		}
		return checkMeanings(id, q)
	case ChoiceQuestion:
		if isBlank(q.Instructions) {
			return errNoInstructions(id)
		}
		return checkChoiceOptions(id, q.Options)
	case ScoreQuestion:
		if isBlank(q.Instructions) {
			return errNoInstructions(id)
		}
		return checkScoreLevels(id, q.Levels)
	}
	return NewConfigurationError(fmt.Sprintf("unknown question %T", question))
}

func errNoInstructions(id string) error {
	return NewConfigurationError(fmt.Sprintf("question %q must have instructions", id))
}

// checkMeanings refuses a blank description of yes or of no.
func checkMeanings(id string, q YesNoQuestion) error {
	if (q.TrueMeans != nil && isBlank(*q.TrueMeans)) || (q.FalseMeans != nil && isBlank(*q.FalseMeans)) {
		return NewConfigurationError(fmt.Sprintf(
			"question %q: true_means and false_means must not be empty when given", id))
	}
	return nil
}

// checkScoreLevels refuses fewer than 2 or more than MaxScoreLevels levels, and a blank one.
func checkScoreLevels(id string, levels []string) error {
	if len(levels) < 2 || len(levels) > MaxScoreLevels {
		return NewConfigurationError(fmt.Sprintf("question %q must have 2 to %d levels", id, MaxScoreLevels))
	}
	if slices.ContainsFunc(levels, isBlank) {
		return NewConfigurationError(fmt.Sprintf("question %q: a level must not be empty", id))
	}
	return nil
}

// checkChoiceOptions refuses fewer than 2 or more than MaxChoiceOptions options, a blank name or description, and
// a name given twice.
func checkChoiceOptions(id string, options []ChoiceOption) error {
	if len(options) < 2 || len(options) > MaxChoiceOptions {
		return NewConfigurationError(fmt.Sprintf("question %q must have 2 to %d options", id, MaxChoiceOptions))
	}
	names := make(map[string]struct{}, len(options))
	for _, option := range options {
		if isBlank(option.Name) || (option.Description != nil && isBlank(*option.Description)) {
			return NewConfigurationError(fmt.Sprintf(
				"question %q: an option's name, and its description when given, must not be empty", id))
		}
		if _, seen := names[option.Name]; seen {
			return NewConfigurationError(fmt.Sprintf("question %q has the option %q twice", id, option.Name))
		}
		names[option.Name] = struct{}{}
	}
	return nil
}

// isBlank reports whether text is empty or Unicode White_Space only (spec §2.5).
func isBlank(text string) bool {
	return strings.TrimSpace(text) == ""
}

func isValidQuestionID(id string) bool {
	if len(id) < 1 || len(id) > MaxQuestionIDLen {
		return false
	}
	for i := 0; i < len(id); i++ {
		b := id[i]
		if !('a' <= b && b <= 'z' || 'A' <= b && b <= 'Z' || '0' <= b && b <= '9' || b == '_' || b == '-') {
			return false
		}
	}
	return true
}

// depthExceeds reports whether a plain JSON value is nested more than limit levels deep: an object or an array is
// one level deeper than the deepest object or array in it, and one that holds neither is one level. It walks
// without recursion.
func depthExceeds(value any, limit int) bool {
	type entry struct {
		value any
		depth int
	}
	stack := []entry{{value, 1}}
	for len(stack) > 0 {
		top := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		var children []any
		switch v := top.value.(type) {
		case map[string]any:
			children = slices.Collect(maps.Values(v))
		case []any:
			children = v
		default:
			continue
		}
		if top.depth > limit {
			return true
		}
		for _, child := range children {
			stack = append(stack, entry{child, top.depth + 1})
		}
	}
	return false
}

// ParseDecision is the answer a provider of kind reads for req from the body of a 2xx answer (spec §7.6). A body
// that breaks the rules is parse; a kind without a decider is configuration.
func ParseDecision(kind ProviderKind, req DecisionRequest, body []byte) (*DecisionResponse, error) {
	switch kind {
	case ProviderKindSystemOne:
		return parseSystemOneAnswer(req, body)
	case ProviderKindOpenRouter:
		return parseOpenRouterDecision(req, body)
	case ProviderKindOpenAI:
		return parseOpenAIDecision(req, body)
	case ProviderKindOpenAICompatible, ProviderKindGemini, ProviderKindAnthropic:
		return nil, NewConfigurationError(fmt.Sprintf("provider kind %s has no decider", kind))
	}
	return nil, NewConfigurationError(fmt.Sprintf("unknown provider kind %q", kind))
}
