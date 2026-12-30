package llmclient

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"strings"
)

type toolUseInFlight struct {
	id        string
	name      string
	toolset   *string
	namespace *string
	args      strings.Builder
	signature strings.Builder
	hasSig    bool
}

// StreamAggregator implements the normative StreamingChunk -> LlmResponse state machine (spec §4.2).
type StreamAggregator struct {
	content        []ContentBlock
	textBuf        strings.Builder
	textPhaseBuf   *string
	textSigBuf     *string
	citationsBuf   []Citation
	thinkingBuf    strings.Builder
	thinkingSigBuf strings.Builder
	hasThinkingSig bool
	thinkingEncBuf strings.Builder
	hasThinkingEnc bool
	thinkingFrom   ProviderKind
	toolUseBuf     *toolUseInFlight
	finishReason   FinishReason
	usage          *TokenUsage
	serviceTier    *string
	modelID        *string
	upstreamRoute  *UpstreamRoute
	sawToolUse     bool
}

// NewStreamAggregator creates an initialized StreamAggregator.
func NewStreamAggregator() *StreamAggregator {
	return &StreamAggregator{
		content: []ContentBlock{},
	}
}

// Push feeds a single StreamingChunk into the aggregator state machine. A structural violation is an
// *AggregatorError; a nil chunk, or a pointer to a variant, is a plain error (CollectStream maps both
// to a parse LlmProviderError).
func (a *StreamAggregator) Push(chunk StreamingChunk) error {
	switch c := chunk.(type) {
	case TextDeltaChunk:
		a.flushThinking()
		// A signature closes the text before it.
		if a.textSigBuf != nil || !equalStrings(c.Phase, a.textPhaseBuf) {
			a.flushText()
			a.textPhaseBuf = c.Phase
		}
		a.textBuf.WriteString(c.Text)
		return nil
	case TextSignatureChunk:
		a.flushThinking()
		signature := c.Signature
		if a.textSigBuf != nil {
			signature = *a.textSigBuf + signature
		}
		a.textSigBuf = &signature
		return nil
	case TextStopChunk:
		a.flushText()
		return nil
	case CitationChunk:
		a.addCitation(c.Citation)
		return nil
	case ThinkingDeltaChunk:
		a.flushText()
		if a.hasThinkingSig || a.hasThinkingEnc {
			a.flushThinking()
		}
		a.thinkingBuf.WriteString(c.Text)
		return nil
	case ThinkingSignatureChunk:
		a.flushText()
		a.hasThinkingSig = true
		a.thinkingFrom = c.Provider
		a.thinkingSigBuf.WriteString(c.Signature)
		return nil
	case ThinkingEncryptedChunk:
		a.flushText()
		a.hasThinkingEnc = true
		a.thinkingFrom = c.Provider
		a.thinkingEncBuf.WriteString(c.Encrypted)
		return nil
	case ThinkingStopChunk:
		a.flushThinking()
		return nil
	case RedactedThinkingChunk:
		a.flushText()
		a.flushThinking()
		a.content = append(a.content, RedactedThinkingBlock{Data: c.Data})
		return nil
	case ProviderToolChunk:
		a.flushText()
		a.flushThinking()
		a.content = append(a.content, ProviderToolBlock{Provider: c.Provider, Data: c.Data})
		return nil
	case ToolUseStartChunk:
		return a.startToolUse(c)
	case ToolUseDeltaChunk:
		if a.toolUseBuf == nil {
			return &AggregatorError{Kind: AggErrUnstartedToolUseDelta}
		}
		a.toolUseBuf.args.WriteString(c.PartialArgs)
		return nil
	case ToolUseSignatureChunk:
		if a.toolUseBuf == nil {
			return &AggregatorError{Kind: AggErrUnstartedToolUseSignature}
		}
		a.toolUseBuf.hasSig = true
		a.toolUseBuf.signature.WriteString(c.Signature)
		return nil
	case ToolUseStopChunk:
		return a.finishToolUse()
	case MessageDeltaChunk:
		return a.applyMessageDelta(c)
	case ModelIDChunk:
		m := c.Model
		a.modelID = &m
		return nil
	case UpstreamRouteChunk:
		r := c.Route
		a.upstreamRoute = &r
		return nil
	}
	// Not one of the closed set of chunk values: nil, or a pointer to a variant (an interface holding
	// *TextDeltaChunk satisfies StreamingChunk but matches no case above). The caller's stream is
	// wrong, not the library's invariant, so it is a parse error, never a panic.
	return fmt.Errorf("unsupported streaming chunk %T", chunk)
}

// addCitation adds a citation to the open text block, or else to the last one in the content.
func (a *StreamAggregator) addCitation(citation Citation) {
	if a.textBuf.Len() > 0 {
		a.citationsBuf = append(a.citationsBuf, citation)
	} else {
		citeLastText(a.content, citation)
	}
}

// startToolUse opens a tool call, which ends the text and the thinking before it.
func (a *StreamAggregator) startToolUse(c ToolUseStartChunk) error {
	a.flushText()
	a.flushThinking()
	if a.toolUseBuf != nil {
		return &AggregatorError{Kind: AggErrOverlappingToolUseStart}
	}
	a.toolUseBuf = &toolUseInFlight{
		id:        c.ID,
		name:      c.Name,
		toolset:   c.Toolset,
		namespace: c.Namespace,
	}
	return nil
}

// finishToolUse closes the tool call in flight: its streamed arguments become the block's input,
// and the block joins the content (spec §4.2).
func (a *StreamAggregator) finishToolUse() error {
	if a.toolUseBuf == nil {
		return &AggregatorError{Kind: AggErrUnstartedToolUseStop}
	}
	inFlight := a.toolUseBuf
	a.toolUseBuf = nil
	input, err := decodeStreamedToolInput(inFlight.args.String())
	if err != nil {
		return err
	}
	var sig *string
	if inFlight.hasSig {
		s := inFlight.signature.String()
		sig = &s
	}
	a.content = append(a.content, ToolUseBlock{
		ID:        inFlight.id,
		Name:      inFlight.name,
		Input:     input,
		Signature: sig,
		Toolset:   inFlight.toolset,
		Namespace: inFlight.namespace,
	})
	a.sawToolUse = true
	return nil
}

// decodeStreamedToolInput parses the concatenated argument deltas of one tool call: empty or JSON
// null is an empty object, anything else must be exactly one JSON object with finite numbers.
func decodeStreamedToolInput(argsStr string) (map[string]any, error) {
	if argsStr == "" {
		return map[string]any{}, nil
	}
	if !rawJSONWellFormed([]byte(argsStr)) {
		return nil, &AggregatorError{Kind: AggErrInvalidToolArgs, Detail: "a string in the tool args holds a lone surrogate"}
	}
	dec := json.NewDecoder(bytes.NewBufferString(argsStr))
	dec.UseNumber()
	var parsed any
	if err := dec.Decode(&parsed); err != nil {
		return nil, &AggregatorError{Kind: AggErrInvalidToolArgs, Detail: err.Error()}
	}
	var trailing any
	if dec.Decode(&trailing) != io.EOF {
		return nil, &AggregatorError{Kind: AggErrInvalidToolArgs, Detail: "unexpected trailing tokens in tool args"}
	}
	if checkFiniteNumbers(parsed) != nil {
		return nil, &AggregatorError{Kind: AggErrInvalidToolArgs, Detail: "a number in the tool args is out of range for a double"}
	}
	if parsed == nil { // a tool without arguments (spec §4.2)
		parsed = map[string]any{}
	}
	obj, ok := parsed.(map[string]any)
	if !ok || obj == nil {
		return nil, &AggregatorError{
			Kind:   AggErrInvalidToolArgs,
			Detail: fmt.Sprintf("tool input must be a JSON object, got %T", parsed),
		}
	}
	return obj, nil
}

// applyMessageDelta records a message delta's finish reason and usage; a later one replaces an earlier.
func (a *StreamAggregator) applyMessageDelta(c MessageDeltaChunk) error {
	if c.FinishReason != nil {
		// A pointer to a variant would pass Finalize's value switch and drop an open tool call.
		if !isFinishReasonValue(c.FinishReason) {
			return fmt.Errorf("unsupported finish reason %T", c.FinishReason)
		}
		a.finishReason = c.FinishReason
	}
	if c.Usage != nil {
		a.usage = cloneUsage(c.Usage)
	}
	if c.ServiceTier != nil {
		a.serviceTier = cloneString(c.ServiceTier)
	}
	return nil
}

// isFinishReasonValue reports whether reason is one of the closed set of values, not a pointer to one.
func isFinishReasonValue(reason FinishReason) bool {
	switch reason.(type) {
	case FinishReasonEndTurn, FinishReasonMaxTokens, FinishReasonStopSequence, FinishReasonToolUse, FinishReasonPaused,
		FinishReasonMalformedOutput, FinishReasonFiltered:
		return true
	}
	return false
}

// Finalize completes aggregation in the exact normative spec §4.2 check order.
func (a *StreamAggregator) Finalize() (*LlmResponse, error) {
	a.flushText()
	a.flushThinking()

	if a.finishReason == nil {
		return nil, &AggregatorError{Kind: AggErrMissingFinishReason}
	}
	finishReason := a.finishReason

	if a.toolUseBuf != nil {
		switch finishReason.(type) {
		case FinishReasonMaxTokens, FinishReasonStopSequence, FinishReasonMalformedOutput, FinishReasonFiltered:
			a.toolUseBuf = nil
		case FinishReasonEndTurn, FinishReasonToolUse, FinishReasonPaused:
			return nil, &AggregatorError{Kind: AggErrUnterminatedToolUse}
		}
	}

	if a.sawToolUse {
		if _, isEndTurn := finishReason.(FinishReasonEndTurn); isEndTurn {
			finishReason = FinishReasonToolUse{}
		}
	}

	modelID := ""
	if a.modelID != nil {
		modelID = *a.modelID
	}

	return &LlmResponse{
		Content:       a.content,
		FinishReason:  finishReason,
		Usage:         a.usage,
		ServiceTier:   a.serviceTier,
		ModelID:       modelID,
		UpstreamRoute: a.upstreamRoute,
	}, nil
}

// equalStrings says whether two optional strings are both absent or the same.
func equalStrings(a, b *string) bool {
	if a == nil || b == nil {
		return a == b
	}
	return *a == *b
}

func (a *StreamAggregator) flushText() {
	if a.textBuf.Len() > 0 || a.textSigBuf != nil {
		a.content = append(a.content, TextBlock{
			Text: a.textBuf.String(), Citations: a.citationsBuf, Phase: a.textPhaseBuf, Signature: a.textSigBuf,
		})
	}
	a.textBuf.Reset()
	a.textPhaseBuf = nil
	a.textSigBuf = nil
	a.citationsBuf = nil
}

func (a *StreamAggregator) flushThinking() {
	text := a.thinkingBuf.String()
	var sig, enc *string
	if a.hasThinkingSig {
		s := a.thinkingSigBuf.String()
		sig = &s
	}
	if a.hasThinkingEnc {
		e := a.thinkingEncBuf.String()
		enc = &e
	}
	a.thinkingBuf.Reset()
	a.thinkingSigBuf.Reset()
	a.hasThinkingSig = false
	a.thinkingEncBuf.Reset()
	a.hasThinkingEnc = false
	from := a.thinkingFrom
	a.thinkingFrom = ""
	if text != "" || sig != nil || enc != nil {
		a.content = append(a.content, ThinkingBlock{
			Text:      text,
			Signature: sig,
			Encrypted: enc,
			Provider:  from,
		})
	}
}
