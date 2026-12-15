package llmclient

import (
	"errors"
	"strings"
)

// MaxSSELineBytes caps a single SSE line length in UTF-8 bytes excluding the line terminator (1 MiB).
const MaxSSELineBytes = 1_048_576

// ErrSSELineTooLong is returned when an SSE line exceeds MaxSSELineBytes.
var ErrSSELineTooLong = errors.New("SSE line exceeded maximum length of 1,048,576 bytes")

// SSEEvent is a parsed Server-Sent Event frame.
type SSEEvent struct {
	Event *string
	Data  string
}

// SSEParser is an incremental bounded WHATWG-subset SSE parser (spec §3).
type SSEParser struct {
	lineBuf   []byte
	started   bool
	event     *string
	dataLines []string
}

// NewSSEParser creates a new SSEParser.
func NewSSEParser() *SSEParser {
	return &SSEParser{}
}

// PushBytes feeds raw bytes and emits any completed SSEEvents.
//
// MaxSSELineBytes caps content bytes excluding the trailing \r\n or \n terminator.
func (p *SSEParser) PushBytes(data []byte) ([]SSEEvent, error) {
	var events []SSEEvent
	for _, b := range data {
		if b == '\n' {
			if len(p.lineBuf) > 0 && p.lineBuf[len(p.lineBuf)-1] == '\r' {
				p.lineBuf = p.lineBuf[:len(p.lineBuf)-1]
			}
			if len(p.lineBuf) > MaxSSELineBytes {
				return nil, ErrSSELineTooLong
			}
			line := strings.ToValidUTF8(string(p.lineBuf), "\uFFFD")
			p.lineBuf = p.lineBuf[:0]
			if ev, ok := p.processLine(line); ok {
				events = append(events, ev)
			}
		} else {
			p.lineBuf = append(p.lineBuf, b)
			// Allow one extra byte while it could still be the \r of a \r\n terminator.
			overLimit := len(p.lineBuf) > MaxSSELineBytes+1 ||
				(len(p.lineBuf) == MaxSSELineBytes+1 && p.lineBuf[len(p.lineBuf)-1] != '\r')
			if overLimit {
				return nil, ErrSSELineTooLong
			}
		}
	}
	return events, nil
}

// Finish flushes any buffered line and unterminated event at EOF.
func (p *SSEParser) Finish() ([]SSEEvent, error) {
	var events []SSEEvent
	if len(p.lineBuf) > 0 {
		if p.lineBuf[len(p.lineBuf)-1] == '\r' {
			p.lineBuf = p.lineBuf[:len(p.lineBuf)-1]
		}
		if len(p.lineBuf) > MaxSSELineBytes {
			return nil, ErrSSELineTooLong
		}
		line := strings.ToValidUTF8(string(p.lineBuf), "\uFFFD")
		p.lineBuf = p.lineBuf[:0]
		if ev, ok := p.processLine(line); ok {
			events = append(events, ev)
		}
	}
	if ev, ok := p.flushEvent(); ok {
		events = append(events, ev)
	}
	return events, nil
}

func (p *SSEParser) processLine(line string) (SSEEvent, bool) {
	// A byte order mark is discarded at the very start of the stream, nowhere else (WHATWG).
	if !p.started {
		p.started = true
		line = strings.TrimPrefix(line, "\ufeff")
	}
	if line == "" {
		return p.flushEvent()
	}
	if strings.HasPrefix(line, ":") {
		return SSEEvent{}, false
	}
	field, rawVal, found := strings.Cut(line, ":")
	if found {
		rawVal = strings.TrimPrefix(rawVal, " ")
	} else {
		rawVal = ""
	}
	switch field {
	case "data":
		p.dataLines = append(p.dataLines, rawVal)
	case "event":
		ev := rawVal
		p.event = &ev
	}
	return SSEEvent{}, false
}

func (p *SSEParser) flushEvent() (SSEEvent, bool) {
	if len(p.dataLines) == 0 && p.event == nil {
		return SSEEvent{}, false
	}
	data := strings.Join(p.dataLines, "\n")
	p.dataLines = p.dataLines[:0]
	ev := p.event
	p.event = nil
	return SSEEvent{Event: ev, Data: data}, true
}

func sseErrorToProviderError(err error) *LlmProviderError {
	if errors.Is(err, ErrSSELineTooLong) {
		return NewParseError(ErrSSELineTooLong.Error())
	}
	return NewParseError(err.Error())
}
