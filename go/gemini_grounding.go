package llmclient

import (
	"maps"
	"strings"
	"unicode/utf8"
)

// geminiGrounding is what a Gemini candidate says about its sources (spec §7), collected over the
// events of a stream, and the answer's text, which the places in it refer to.
type geminiGrounding struct {
	metadata map[string]any
	answer   strings.Builder
	// blockStart is where the last text block begins in answer.
	blockStart int
	blockOpen  bool
}

func (g *geminiGrounding) addText(text string) {
	if !g.blockOpen {
		g.blockStart = g.answer.Len()
		g.blockOpen = true
	}
	g.answer.WriteString(text)
}

func (g *geminiGrounding) closeText() { g.blockOpen = false }

// add joins the lists and lets any other later value replace the earlier one.
func (g *geminiGrounding) add(candidate map[string]any) {
	for _, name := range []string{"groundingMetadata", "urlContextMetadata"} {
		later, ok := jsonMap(candidate, name)
		if !ok {
			continue
		}
		held, ok := jsonMap(g.metadata, name)
		if !ok {
			if g.metadata == nil {
				g.metadata = map[string]any{}
			}
			g.metadata[name] = maps.Clone(later)
			continue
		}
		for key, value := range later {
			first, isList := held[key].([]any)
			second, alsoList := value.([]any)
			if isList && alsoList {
				held[key] = append(first[:len(first):len(first)], second...)
			} else {
				held[key] = value
			}
		}
	}
}

// takeMetadata returns the metadata collected so far, nil for none, and forgets it.
func (g *geminiGrounding) takeMetadata() map[string]any {
	data := g.metadata
	g.metadata = nil
	return data
}

func (g *geminiGrounding) citations() []Citation {
	grounding, _ := jsonMap(g.metadata, "groundingMetadata")
	supports, _ := jsonSlice(grounding, "groundingSupports")
	sources, _ := jsonSlice(grounding, "groundingChunks")
	var found []Citation
	for _, item := range supports {
		support, _ := item.(map[string]any)
		indices, _ := jsonSlice(support, "groundingChunkIndices")
		start, end := g.span(support)
		for _, index := range indices {
			at, ok := asNonNegInt(index)
			if !ok || at >= uint64(len(sources)) {
				continue
			}
			source, _ := sources[at].(map[string]any)
			if citation, ok := geminiSource(source); ok {
				citation.Start, citation.End = start, end
				found = append(found, citation)
			}
		}
	}
	return found
}

// geminiSource is the source a grounding chunk names: a web page, or text of a stored file (spec §7).
func geminiSource(chunk map[string]any) (Citation, bool) {
	if web, ok := jsonMap(chunk, "web"); ok {
		citation := Citation{URL: nonEmptyString(web, "uri"), Title: nonEmptyString(web, "title")}
		return citation, citation.URL != nil
	}
	retrieved, _ := jsonMap(chunk, "retrievedContext")
	citation := Citation{
		URL:       nonEmptyString(retrieved, "uri"),
		Title:     nonEmptyString(retrieved, "title"),
		CitedText: nonEmptyString(retrieved, "text"),
	}
	if page, ok := jsonTokenCount(retrieved, "pageNumber"); ok {
		citation.Page = &page
	}
	return citation, citation.URL != nil || citation.Title != nil
}

// span gives a segment's bytes of the answer as code points of the last text block, nil when the
// segment is not part of that block or does not match its text.
func (g *geminiGrounding) span(support map[string]any) (start, end *uint64) {
	segment, _ := jsonMap(support, "segment")
	from, ok := uint64(0), true
	if segment["startIndex"] != nil {
		from, ok = jsonTokenCount(segment, "startIndex")
	}
	to, hasEnd := jsonTokenCount(segment, "endIndex")
	answer := g.answer.String()
	if !ok || !hasEnd || from < uint64(g.blockStart) || to <= from || to > uint64(len(answer)) {
		return nil, nil
	}
	before, cited := answer[g.blockStart:from], answer[from:to]
	if !utf8.ValidString(before) || !utf8.ValidString(cited) {
		return nil, nil // the range cuts a character
	}
	if text, ok := jsonString(segment, "text"); ok && text != cited {
		return nil, nil
	}
	first := uint64(utf8.RuneCountInString(before))
	last := first + uint64(utf8.RuneCountInString(cited))
	return &first, &last
}
