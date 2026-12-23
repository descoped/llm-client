package llmclient

import (
	"cmp"
	"slices"
	"strings"
)

// sentSecret is one secret a call sent, with the text that replaces it in an error.
type sentSecret struct {
	secret   *secretBytes
	redacted string
}

// sentSecrets holds a call's own copy of every secret it sent, the longest first, to keep them out of its errors
// when the vendor repeats them (spec §2.6). The provider or an MCP server's credential may be closed while the call
// is in flight; the copy lasts until the call or its stream ends, which wipes it. Only the goroutine that runs the
// call, or produces its stream, uses it.
type sentSecrets struct{ longestFirst []sentSecret }

// newSentSecrets takes over secrets.
func newSentSecrets(secrets []sentSecret) *sentSecrets {
	slices.SortStableFunc(secrets, func(a, b sentSecret) int { return cmp.Compare(len(b.secret.b), len(a.secret.b)) })
	return &sentSecrets{longestFirst: secrets}
}

// wipe zeroes the copies.
func (s *sentSecrets) wipe() {
	for _, sent := range s.longestFirst {
		clear(sent.secret.b)
	}
	s.longestFirst = nil
}

// at is the secret text holds at index i, the longest when there are several.
func (s *sentSecrets) at(text string, i int) (sentSecret, bool) {
	for _, sent := range s.longestFirst {
		// The conversion in a comparison makes no copy of the secret.
		if n := len(sent.secret.b); n <= len(text)-i && text[i:i+n] == string(sent.secret.b) {
			return sent, true
		}
	}
	return sentSecret{}, false
}

// redact is text with every secret in it replaced: one pass from the left, so a replacement is never itself
// searched.
func (s *sentSecrets) redact(text string) string {
	var out strings.Builder
	kept := 0 // where the text not yet written to out starts
	for i := 0; i < len(text); {
		sent, found := s.at(text, i)
		if !found {
			i++
			continue
		}
		out.WriteString(text[kept:i])
		out.WriteString(sent.redacted)
		i += len(sent.secret.b)
		kept = i
	}
	if kept == 0 {
		return text
	}
	out.WriteString(text[kept:])
	return out.String()
}

// clean is err without any of the secrets in its text; err itself is not changed.
func (s *sentSecrets) clean(err *LlmProviderError) *LlmProviderError {
	switch err.Kind {
	case ErrKindCancelled, ErrKindCapabilityUnsupported, ErrKindContextExceeded, ErrKindUpstreamTimeout:
		// No text of the vendor's: a model the caller named, or a closed value.
		return err
	case ErrKindFiltered:
		other, ok := err.Reason.(SafetyCategoryOther)
		if !ok {
			return err
		}
		cleaned := *err
		cleaned.Reason = SafetyCategoryOther{Reason: s.redact(other.Reason)}
		return &cleaned
	case ErrKindRateLimited, ErrKindConfiguration, ErrKindTransient, ErrKindStatus, ErrKindParse, ErrKindHTTP, ErrKindInternal:
	}
	cleaned := *err
	cleaned.Message = s.redact(err.Message)
	return &cleaned
}
