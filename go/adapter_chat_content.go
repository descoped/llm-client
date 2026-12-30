package llmclient

import (
	"fmt"
	"strings"
)

// The content of a Chat Completions message as a list of typed parts, read and sent back (spec §7).

const aChatContentPart = "a Chat Completions content part"

// chatContentPieces are the pieces of the content of a message or a delta, which is a string, a list of typed parts,
// or null or absent when there is none. Each is a TextBlock, a ThinkingBlock or, for a part without a kind of its
// own, a ProviderToolBlock of kind.
func chatContentPieces(msg map[string]any, kind ProviderKind) ([]ContentBlock, error) {
	switch content := msg["content"].(type) {
	case nil:
		return nil, nil
	case string:
		if content == "" {
			return nil, nil
		}
		return []ContentBlock{TextBlock{Text: content}}, nil
	case []any:
		var pieces []ContentBlock
		for _, raw := range content {
			piece, err := chatContentPiece(raw, kind)
			if err != nil {
				return nil, err
			}
			if piece != nil {
				pieces = append(pieces, piece)
			}
		}
		return pieces, nil
	}
	return nil, NewParseError("the content of a Chat Completions message is neither a string nor a list")
}

// chatContentPiece is one part of a content list, nil for a part that holds nothing.
func chatContentPiece(raw any, kind ProviderKind) (ContentBlock, error) {
	part, partType, err := typedEntry(raw, aChatContentPart)
	if err != nil {
		return nil, err
	}
	switch partType {
	case "text":
		text, ok := jsonString(part, "text")
		if !ok {
			return nil, NewParseError("a Chat Completions text part has no string text")
		}
		if text == "" {
			return nil, nil
		}
		return TextBlock{Text: text}, nil
	case "thinking":
		text, ok := chatThinkingText(part)
		if !ok {
			break
		}
		signature := nonEmptyString(part, "signature")
		switch {
		case signature != nil:
			return ThinkingBlock{Text: text, Signature: signature, Provider: kind}, nil
		case text != "":
			return ThinkingBlock{Text: text}, nil
		}
		return nil, nil
	}
	return ProviderToolBlock{Provider: kind, Data: part}, nil
}

// chatThinkingText is the joined text of a thinking part, false when it holds anything but text entries.
func chatThinkingText(part map[string]any) (string, bool) {
	entries, ok := jsonSlice(part, "thinking")
	if !ok {
		return "", false
	}
	var joined strings.Builder
	for _, raw := range entries {
		entry, _ := raw.(map[string]any)
		text, ok := jsonString(entry, "text")
		if !ok || entry["type"] != "text" {
			return "", false
		}
		joined.WriteString(text)
	}
	return joined.String(), true
}

// joinChatContent adds the pieces of a message's content to its blocks as the aggregator does (spec §4.2), the
// citations to the last text among them.
func joinChatContent(content, pieces []ContentBlock, citations []Citation) []ContentBlock {
	// A refusal before the content is a text block of its own.
	start := len(content)
	for _, piece := range pieces {
		content = addChatPiece(content, piece, start)
	}
	for at := len(content) - 1; at >= start; at-- {
		if text, ok := content[at].(TextBlock); ok {
			text.Citations = citations
			content[at] = text
			break
		}
	}
	return content
}

// addChatPiece adds one piece to the blocks: a text goes on with the text before it, from start on, and a thought with
// the thought before it, without a signature.
func addChatPiece(content []ContentBlock, piece ContentBlock, start int) []ContentBlock {
	last := len(content) - 1
	if last < 0 {
		return append(content, piece)
	}
	switch piece := piece.(type) {
	case TextBlock:
		if before, ok := content[last].(TextBlock); ok && last >= start {
			before.Text += piece.Text
			content[last] = before
			return content
		}
	case ThinkingBlock:
		if before, ok := content[last].(ThinkingBlock); ok && before.Signature == nil {
			piece.Text = before.Text + piece.Text
			content[last] = piece
			return content
		}
	}
	return append(content, piece)
}

// chatContentParts is the content of an assistant message as a list of parts, nil when nothing in it goes back
// as a part: a block of this provider kind that has no other form, or reasoning that the profile's reasoningField sends
// in the content.
func chatContentParts(blocks []ContentBlock, kind ProviderKind, reasoningField *ReasoningField) ([]any, error) {
	reasoningInContent := reasoningField != nil && *reasoningField == ReasoningFieldContent
	var parts []any
	needsParts := false
	for _, block := range blocks {
		switch b := block.(type) {
		case TextBlock:
			if b.Text != "" {
				parts = append(parts, chatTextPart(b.Text))
			}
			continue
		case ThinkingBlock:
			if part, signed := chatThinkingInput(b, kind); part != nil {
				needsParts = needsParts || signed || reasoningInContent
				parts = append(parts, part)
			}
			continue
		case ProviderToolBlock:
			if b.Provider == kind {
				needsParts = true
				parts = append(parts, b.Data)
			}
			continue
		case ToolUseBlock, RedactedThinkingBlock, ImageBlock, DocumentBlock, ToolResultBlock:
			continue
		}
		return nil, NewInternalError(fmt.Sprintf("unreachable content block %T", block))
	}
	if !needsParts {
		return nil, nil
	}
	return parts, nil
}

// chatThinkingInput is a thinking block as the part that goes back to a provider of kind, nil when it does not: signed
// thinking of the kind's own, or only a text.
func chatThinkingInput(b ThinkingBlock, kind ProviderKind) (part map[string]any, signed bool) {
	switch {
	case b.Signature != nil && b.Provider == kind:
		return chatThinkingPart(b.Text, b.Signature), true
	case b.Signature == nil && b.Encrypted == nil && b.Text != "":
		return chatThinkingPart(b.Text, nil), false
	}
	return nil, false
}

func chatTextPart(text string) map[string]any {
	return map[string]any{"type": "text", "text": text}
}

func chatThinkingPart(text string, signature *string) map[string]any {
	entries := []any{}
	if text != "" {
		entries = append(entries, chatTextPart(text))
	}
	part := map[string]any{"type": "thinking", "thinking": entries}
	if signature != nil {
		part["signature"] = *signature
	}
	return part
}
