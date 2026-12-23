package llmclient

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net/http"
	"slices"
	"strings"
)

// OpenAI's decision route (spec §7.6, OpenAI): POST {base}/v1/decisions. The openai provider gives out the decider;
// the body is written here, and the answer is read with System One's readers for the body, the usage, the numbers
// and the fields both wires have.

// openAIDecisionOverContext is OpenAI's message for a state longer than the model reads, lowercased: a 400 with no
// code.
const openAIDecisionOverContext = "decision input exceeds the token limit"

// openAIDecider is what OpenAIResponsesProvider.Decider gives out: its calls go through the provider's connection.
type openAIDecider struct{ p *OpenAIResponsesProvider }

// Capabilities is every question type, with JSON states, states of parts and refusals, and no definitions of yes and
// no, for which OpenAI's predicate has no field.
func (openAIDecider) Capabilities() DecisionCapabilities {
	return DecisionCapabilities{
		QuestionTypes:    NewQuestionTypeSet(AllQuestionTypes()...),
		YesNoDefinitions: false,
		StateJSON:        true,
		StateParts:       true,
		Refusal:          true,
	}
}

func (d openAIDecider) Decide(ctx context.Context, req DecisionRequest) (*DecisionResponse, error) {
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
	body, err := openAIDecisionBody(req)
	if err != nil {
		return nil, err
	}
	return unaryCall(p.egress, ctx, decideCall(req.Model, readDecisionUsage),
		// Built at each attempt, once admitted (spec §6.2.1).
		attemptPost{
			request: req,
			url:     p.decisionsURL,
			encode:  func() ([]byte, error) { return body, nil },
			headers: func(r *http.Request) error { return p.applyHeaders(r, false) },
		}.build,
		func(r errorResponse) *LlmProviderError { return classifyOpenAIDecisionError(r, req.Model) },
		func(raw []byte) (*DecisionResponse, error) { return parseOpenAIDecision(req, raw) },
		decideCallUsage,
	)
}

// openAIDecisionBody is the body of POST /v1/decisions: the questions as a list in the order asked, each named by
// its id. The request has been checked, but for the form of its state.
func openAIDecisionBody(req DecisionRequest) ([]byte, error) {
	input, err := openAIDecisionInput(req.State)
	if err != nil {
		return nil, err
	}
	questions := make([]any, 0, len(req.Questions))
	for _, question := range req.Questions {
		wire, err := openAIQuestion(question)
		if err != nil {
			return nil, err
		}
		questions = append(questions, wire)
	}
	body, err := withProviderOptions(
		map[string]any{"model": req.Model, "input": input, "questions": questions}, req.ProviderOptions)
	if err != nil {
		return nil, err
	}
	return attemptBody(body, "OpenAI decision request")
}

// openAIDecisionInput is the state as input: the text, or a user message with the JSON value or the parts, in the
// order given, as its content.
func openAIDecisionInput(state DecisionState) (any, error) {
	switch s := state.(type) {
	case TextState:
		return s.Text, nil
	case JSONState:
		part, err := openAIJSONPart(s.Value)
		if err != nil {
			return nil, err
		}
		return openAIUserInput(part), nil
	case PartsState:
		content := make([]any, 0, len(s.Parts))
		for _, part := range s.Parts {
			wire, err := openAIStatePart(part)
			if err != nil {
				return nil, err
			}
			content = append(content, wire)
		}
		return openAIUserInput(content...), nil
	}
	return nil, NewInternalError(fmt.Sprintf("unreachable decision state %T", state))
}

// openAIUserInput is the input of one user message with content as its parts.
func openAIUserInput(content ...any) []any {
	return []any{map[string]any{"role": "user", "content": content}}
}

// openAIStatePart is a part of a state as OpenAI takes it, by its type: input_text, input_json or input_image.
func openAIStatePart(part StatePart) (map[string]any, error) {
	switch p := part.(type) {
	case TextPart:
		return map[string]any{"type": "input_text", "text": p.Text}, nil
	case JSONPart:
		return openAIJSONPart(p.Value)
	case ImagePart:
		url, err := mediaURL(p.Source)
		if err != nil {
			return nil, err
		}
		return map[string]any{"type": "input_image", "image_url": url}, nil
	}
	return nil, NewInternalError(fmt.Sprintf("unreachable state part %T", part))
}

// openAIJSONPart is JSON as an input_json part. OpenAI takes it as an object or an array of objects, so an array
// that holds anything else is refused.
func openAIJSONPart(value any) (map[string]any, error) {
	plain, err := plainStateValue(value)
	if err != nil {
		return nil, err
	}
	if items, ok := plain.([]any); ok &&
		slices.ContainsFunc(items, func(item any) bool { _, isObject := item.(map[string]any); return !isObject }) {
		return nil, NewConfigurationError("openai takes JSON in a state as an object or an array of objects")
	}
	return map[string]any{"type": "input_json", "data": plain}, nil
}

// openAIQuestion is a question as OpenAI takes it, by its type: predicate, choice or score.
func openAIQuestion(question Question) (map[string]any, error) {
	switch q := question.(type) {
	case YesNoQuestion:
		// Definitions of yes and no were refused with the capabilities.
		return map[string]any{"type": "predicate", "name": q.ID, "instructions": q.Instructions}, nil
	case ChoiceQuestion:
		choices := make([]any, 0, len(q.Options))
		for _, option := range q.Options {
			choice := map[string]any{"value": option.Name}
			if option.Description != nil {
				choice["description"] = *option.Description
			}
			choices = append(choices, choice)
		}
		return map[string]any{
			"type": "choice", "name": q.ID, "instructions": q.Instructions, "choices": choices}, nil
	case ScoreQuestion:
		levels := make([]any, 0, len(q.Levels))
		for _, level := range q.Levels {
			levels = append(levels, map[string]any{"label": level})
		}
		return map[string]any{
			"type": "score", "name": q.ID, "instructions": q.Instructions, "levels": levels}, nil
	}
	return nil, NewInternalError(fmt.Sprintf("unreachable question %T", question))
}

// parseOpenAIDecision is the answer to req in the body of a 2xx answer (spec §7.6, OpenAI, "Reading the answer").
func parseOpenAIDecision(req DecisionRequest, raw []byte) (*DecisionResponse, error) {
	body, err := readSystemOneBody(raw)
	if err != nil {
		return nil, err
	}
	if err := refuseUpstreamError(ProviderKindOpenAI, body, func(r errorResponse) *LlmProviderError {
		return classifyOpenAIDecisionError(r, req.Model)
	}); err != nil {
		return nil, err
	}
	resp := &DecisionResponse{Model: nonEmptyString(body, "model"), Usage: decisionUsage(body)}
	list, ok := jsonSlice(body, "answers")
	if !ok {
		return nil, NewParseError("the decision answer has no list of answers")
	}
	delete(body, "model")
	delete(body, "usage")
	delete(body, "answers")
	if len(body) > 0 {
		resp.Vendor = body
	}
	byID, err := openAIAnswersByID(req.Questions, list)
	if err != nil {
		return nil, err
	}
	resp.Answers = make([]Answer, 0, len(req.Questions))
	for _, question := range req.Questions {
		fields, ok := byID[question.QuestionID()]
		if !ok {
			return nil, NewParseError(fmt.Sprintf("no answer to %q", question.QuestionID()))
		}
		answer, err := openAIAnswers.read(question, fields)
		if err != nil {
			return nil, err
		}
		resp.Answers = append(resp.Answers, answer)
	}
	return resp, nil
}

// openAIAnswersByID is the fields of each answer of list by its name, which is taken from them: the id of one of
// questions, each once.
func openAIAnswersByID(questions []Question, list []any) (map[string]map[string]any, error) {
	asked := make(map[string]struct{}, len(questions))
	for _, question := range questions {
		asked[question.QuestionID()] = struct{}{}
	}
	byID := make(map[string]map[string]any, len(list))
	for _, item := range list {
		fields, ok := item.(map[string]any)
		if !ok {
			return nil, NewParseError("an answer is not an object")
		}
		name, ok := jsonString(fields, "name")
		if !ok {
			return nil, NewParseError("an answer has no name")
		}
		if _, ok := asked[name]; !ok {
			return nil, NewParseError(fmt.Sprintf("an answer named %q, which is not the id of a question", name))
		}
		if _, seen := byID[name]; seen {
			return nil, NewParseError(fmt.Sprintf("two answers to %q", name))
		}
		delete(fields, "name")
		byID[name] = fields
	}
	return byID, nil
}

// openAIAnswers is OpenAI's form: probabilities are a list of entries, each with the option name or the level index
// as its value.
var openAIAnswers = answerForm{
	yesNoType:  "predicate",
	yesNoField: "probability",
	byName: func(value any, names []string) ([]float64, error) {
		return listedProbabilities(value, len(names), func(entry any) int {
			name, ok := entry.(string)
			if !ok {
				return -1
			}
			return slices.Index(names, name)
		})
	},
	byLevel: func(value any, count int) ([]float64, error) {
		return listedProbabilities(value, count, func(entry any) int {
			index, ok := numberOf(entry)
			if !ok || index != math.Trunc(index) || index < 0 || index >= float64(count) {
				return -1
			}
			return int(index)
		})
	},
}

// listedProbabilities reads the probabilities of a list of { value, probability } entries, one for each of count
// options or levels: indexOf gives the place of an entry's value, -1 when it has none. They are returned in that
// order and add up to 1 within decisionSumTolerance.
func listedProbabilities(value any, count int, indexOf func(any) int) ([]float64, error) {
	entries, ok := value.([]any)
	if !ok {
		return nil, errors.New("probabilities is not a list")
	}
	if len(entries) != count {
		return nil, errors.New("probabilities does not have one entry per option or level")
	}
	// One entry for each place and none twice, so every place is filled.
	read := make([]float64, count)
	seen := make([]bool, count)
	for _, item := range entries {
		entry, ok := item.(map[string]any)
		if !ok {
			return nil, errors.New("an entry of probabilities is not an object")
		}
		index := indexOf(entry["value"])
		if index < 0 {
			return nil, errors.New("an entry of probabilities has a value that is not an option or level")
		}
		if seen[index] {
			return nil, fmt.Errorf("probabilities has the value %v twice", entry["value"])
		}
		p, ok := probabilityOf(entry["probability"])
		if !ok {
			return nil, fmt.Errorf("the probability of %v is not a number from 0 to 1", entry["value"])
		}
		read[index], seen[index] = p, true
	}
	return read, checkAddsUpToOne(read)
}

// classifyOpenAIDecisionError classifies an error of the decision route (spec §7.6, OpenAI, "Errors"): a
// 400 for a state longer than the model reads, which has no code and which only this route sends, and else the openai
// kind's errors.
func classifyOpenAIDecisionError(r errorResponse, model string) *LlmProviderError {
	if r.status == http.StatusBadRequest {
		body, _ := decodeJSONMap(r.body)
		fields, _ := jsonMap(body, "error")
		errType := nonEmptyString(fields, "type")
		message, _ := jsonString(fields, "message")
		if nonEmptyString(fields, "code") == nil &&
			(errType == nil || *errType == "invalid_request_error") &&
			strings.Contains(strings.ToLower(message), openAIDecisionOverContext) {
			return NewContextExceededError(model)
		}
	}
	return classifyOpenAIDialect(r, model)
}
