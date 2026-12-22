package llmclient

import (
	"errors"
	"strings"
	"unicode/utf8"
)

// MaxSSELineBytes caps one line in UTF-8 bytes, its terminator excluded (32 MiB); it is as large as
// an event, because vendors send a whole event as one data: line (spec §3).
const MaxSSELineBytes = 33_554_432

// MaxSSEEventBytes caps one event's data (its data: values joined with \n) in UTF-8 bytes; it
// equals the unary body cap so a stream accepts every response that Dispatch accepts (spec §3).
const MaxSSEEventBytes = 33_554_432

// ErrSSELineTooLong is returned when an SSE line exceeds MaxSSELineBytes.
var ErrSSELineTooLong = errors.New("SSE line exceeded maximum length of 33,554,432 bytes")

// ErrSSEEventTooLarge is returned when one event's data exceeds MaxSSEEventBytes.
var ErrSSEEventTooLarge = errors.New("SSE event data exceeded maximum size of 33,554,432 bytes")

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
	// dataBytes is the UTF-8 length of dataLines joined with \n.
	dataBytes int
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
		if b != '\n' {
			p.lineBuf = append(p.lineBuf, b)
			// Allow one extra byte while it could still be the \r of a \r\n terminator.
			overLimit := len(p.lineBuf) > MaxSSELineBytes+1 ||
				(len(p.lineBuf) == MaxSSELineBytes+1 && p.lineBuf[len(p.lineBuf)-1] != '\r')
			if overLimit {
				return nil, ErrSSELineTooLong
			}
			continue
		}
		ev, ok, err := p.endLine()
		if err != nil {
			return nil, err
		}
		if ok {
			events = append(events, ev)
		}
	}
	return events, nil
}

// Finish flushes any buffered line and unterminated event at EOF.
func (p *SSEParser) Finish() ([]SSEEvent, error) {
	var events []SSEEvent
	if len(p.lineBuf) > 0 {
		ev, ok, err := p.endLine()
		if err != nil {
			return nil, err
		}
		if ok {
			events = append(events, ev)
		}
	}
	if ev, ok := p.flushEvent(); ok {
		events = append(events, ev)
	}
	return events, nil
}

// endLine ends the buffered line at its terminator (or at EOF): it drops one trailing \r, enforces
// MaxSSELineBytes, decodes the bytes as UTF-8 and processes the line.
func (p *SSEParser) endLine() (SSEEvent, bool, error) {
	if len(p.lineBuf) > 0 && p.lineBuf[len(p.lineBuf)-1] == '\r' {
		p.lineBuf = p.lineBuf[:len(p.lineBuf)-1]
	}
	if len(p.lineBuf) > MaxSSELineBytes {
		return SSEEvent{}, false, ErrSSELineTooLong
	}
	line := decodeUTF8(p.lineBuf)
	p.lineBuf = p.lineBuf[:0]
	return p.processLine(line)
}

// decodeUTF8 is b as text, as the WHATWG decoder reads it (spec §3): each maximal subpart of an invalid sequence
// becomes one U+FFFD, so a character cut short is one and bytes that start nothing are one each.
func decodeUTF8(b []byte) string {
	if utf8.Valid(b) {
		return string(b)
	}
	var out strings.Builder
	for len(b) > 0 {
		r, size := utf8.DecodeRune(b)
		if r == utf8.RuneError && size == 1 {
			// FullRune is false while the bytes are the start of a character.
			for size < len(b) && !utf8.FullRune(b[:size+1]) {
				size++
			}
		}
		out.WriteRune(r)
		b = b[size:]
	}
	return out.String()
}

func (p *SSEParser) processLine(line string) (SSEEvent, bool, error) {
	// A byte order mark is discarded at the very start of the stream, nowhere else (WHATWG).
	if !p.started {
		p.started = true
		line = strings.TrimPrefix(line, "\ufeff")
	}
	if line == "" {
		ev, ok := p.flushEvent()
		return ev, ok, nil
	}
	if strings.HasPrefix(line, ":") {
		return SSEEvent{}, false, nil
	}
	field, rawVal, found := strings.Cut(line, ":")
	if found {
		rawVal = strings.TrimPrefix(rawVal, " ")
	} else {
		rawVal = ""
	}
	switch field {
	case "data":
		if len(p.dataLines) > 0 {
			p.dataBytes++
		}
		p.dataBytes += len(rawVal)
		if p.dataBytes > MaxSSEEventBytes {
			return SSEEvent{}, false, ErrSSEEventTooLarge
		}
		p.dataLines = append(p.dataLines, rawVal)
	case "event":
		ev := rawVal
		p.event = &ev
	}
	return SSEEvent{}, false, nil
}

func (p *SSEParser) flushEvent() (SSEEvent, bool) {
	if len(p.dataLines) == 0 && p.event == nil {
		return SSEEvent{}, false
	}
	data := strings.Join(p.dataLines, "\n")
	p.dataLines = p.dataLines[:0]
	p.dataBytes = 0
	ev := p.event
	p.event = nil
	return SSEEvent{Event: ev, Data: data}, true
}

func sseErrorToProviderError(err error) *LlmProviderError {
	if errors.Is(err, ErrSSELineTooLong) {
		return NewParseError(ErrSSELineTooLong.Error())
	}
	if errors.Is(err, ErrSSEEventTooLarge) {
		return NewParseError(ErrSSEEventTooLarge.Error())
	}
	return NewParseError(err.Error())
}
