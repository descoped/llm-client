package llmclient_test

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"slices"
	"testing"
	"time"

	llmclient "github.com/descoped/llm-client/go"
)

// A provider of your own (spec §2.5): a test double that is its own Chat and SpeechGenerator, whose DispatchStream
// and GenerateSpeechStream are made with NewChunkStream and NewSpeechStream. NoCalls stands for the call interfaces
// it does not have.
type doubleProvider struct {
	llmclient.NoCalls
	chunks iter.Seq2[llmclient.StreamingChunk, error]
	speech iter.Seq2[llmclient.SpeechChunk, error]
}

var (
	_ llmclient.Provider        = (*doubleProvider)(nil)
	_ llmclient.Chat            = (*doubleProvider)(nil)
	_ llmclient.SpeechGenerator = (*doubleProvider)(nil)
)

func (p *doubleProvider) Close() error                         { return nil }
func (p *doubleProvider) Name() string                         { return "double" }
func (p *doubleProvider) Kind() llmclient.ProviderKind         { return llmclient.ProviderKindOpenAICompatible }
func (p *doubleProvider) AuthMode() llmclient.ProviderAuthMode { return llmclient.AuthModeUnspecified }

func (p *doubleProvider) Chat() (llmclient.Chat, bool) { return p, p.chunks != nil }

func (p *doubleProvider) Capabilities() llmclient.ChatCapabilitySet {
	return llmclient.NewChatCapabilitySet(llmclient.CapabilityStreaming)
}
func (p *doubleProvider) MinOutputTokens() uint32 { return 1 }

func (p *doubleProvider) Dispatch(context.Context, llmclient.LlmRequest) (*llmclient.LlmResponse, error) {
	return nil, errors.New("not used")
}

func (p *doubleProvider) DispatchStream(ctx context.Context, _ llmclient.LlmRequest) (*llmclient.ChunkStream, error) {
	return llmclient.NewChunkStream(ctx, p.chunks), nil
}

func (p *doubleProvider) ListModels(context.Context) ([]llmclient.ModelInfo, error) {
	return nil, errors.New("not used")
}

func (p *doubleProvider) SpeechGenerator() (llmclient.SpeechGenerator, bool) {
	return p, p.speech != nil
}

func (p *doubleProvider) GenerateSpeech(context.Context, llmclient.SpeechRequest) (*llmclient.SpeechResponse, error) {
	return nil, errors.New("not used")
}

func (p *doubleProvider) GenerateSpeechStream(ctx context.Context, _ llmclient.SpeechRequest) (*llmclient.SpeechStream, error) {
	return llmclient.NewSpeechStream(ctx, p.speech), nil
}

// endless yields chunk until yield returns false, then closes returned: the test sees when the sequence has stopped.
func endless[C any](chunk C, returned chan<- struct{}) iter.Seq2[C, error] {
	return func(yield func(C, error) bool) {
		defer close(returned)
		for yield(chunk, nil) {
		}
	}
}

// blocked yields one chunk, then waits for ctx and returns; returned is closed when it has.
func blocked[C any](ctx context.Context, chunk C, returned chan<- struct{}) iter.Seq2[C, error] {
	return func(yield func(C, error) bool) {
		defer close(returned)
		if yield(chunk, nil) {
			<-ctx.Done()
		}
	}
}

func isKind(err error, kind llmclient.LlmProviderErrorKind) bool {
	var pe *llmclient.LlmProviderError
	return errors.As(err, &pe) && pe.Kind == kind
}

func stopped(t *testing.T, returned <-chan struct{}, what string) {
	t.Helper()
	select {
	case <-returned:
	case <-time.After(5 * time.Second):
		t.Fatalf("%s: the sequence did not return", what)
	}
}

func TestCallerChunkStreamCollects(t *testing.T) {
	ctx := context.Background()
	model := "double-1"
	chunks := []llmclient.StreamingChunk{
		llmclient.ModelIDChunk{Model: model},
		llmclient.TextDeltaChunk{Text: "PO"},
		llmclient.TextDeltaChunk{Text: "NG"},
		llmclient.MessageDeltaChunk{
			FinishReason: llmclient.FinishReasonEndTurn{},
			Usage:        &llmclient.TokenUsage{InputTokens: new(uint64(3)), OutputTokens: new(uint64(1))},
		},
	}
	var provider llmclient.Provider = &doubleProvider{chunks: func(yield func(llmclient.StreamingChunk, error) bool) {
		for _, chunk := range chunks {
			if !yield(chunk, nil) {
				return
			}
		}
	}}
	chat, ok := provider.Chat()
	if !ok {
		t.Fatal("the double gives out no chat")
	}
	stream, err := chat.DispatchStream(ctx, llmclient.LlmRequest{Model: model, MaxTokens: 16})
	if err != nil {
		t.Fatalf("DispatchStream: %v", err)
	}
	var seen []llmclient.StreamingChunk
	reply, err := llmclient.CollectStream(stream, func(chunk llmclient.StreamingChunk) { seen = append(seen, chunk) })
	if err != nil {
		t.Fatalf("CollectStream: %v", err)
	}
	if reply.Text() != "PONG" || reply.ModelID != model || *reply.Usage.OutputTokens != 1 {
		t.Errorf("unexpected reply: %+v", reply)
	}
	if _, ok := reply.FinishReason.(llmclient.FinishReasonEndTurn); !ok {
		t.Errorf("finish reason: %#v", reply.FinishReason)
	}
	if !slices.Equal(seen, chunks) {
		t.Errorf("onChunk saw %v", seen)
	}
	// After the end, the stream stays ended and Close does nothing more.
	if chunk, ok, err := stream.Next(); chunk != nil || ok || err != nil {
		t.Errorf("Next after the end: %v, %v, %v", chunk, ok, err)
	}
	if err := stream.Close(); err != nil {
		t.Errorf("Close after the end: %v", err)
	}
}

func TestCallerChunkStreamEndsWithTheSequencesError(t *testing.T) {
	failure := llmclient.NewTransientError(503, "upstream went away")
	stream := llmclient.NewChunkStream(context.Background(), func(yield func(llmclient.StreamingChunk, error) bool) {
		if yield(llmclient.TextDeltaChunk{Text: "half"}, nil) {
			yield(nil, failure)
		}
	})
	var texts []string
	_, err := llmclient.CollectStream(stream, func(chunk llmclient.StreamingChunk) {
		texts = append(texts, chunk.(llmclient.TextDeltaChunk).Text)
	})
	if !errors.Is(err, failure) || !slices.Equal(texts, []string{"half"}) {
		t.Fatalf("CollectStream: %v after %v", err, texts)
	}
}

func TestCallerChunkStreamCloseStopsTheSequence(t *testing.T) {
	returned := make(chan struct{})
	stream := llmclient.NewChunkStream(context.Background(), endless[llmclient.StreamingChunk](
		llmclient.TextDeltaChunk{Text: "again"}, returned))
	if _, ok, err := stream.Next(); !ok || err != nil {
		t.Fatalf("Next: %v, %v", ok, err)
	}
	if err := stream.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	// Close returns once the sequence has.
	select {
	case <-returned:
	default:
		t.Fatal("Close returned before the sequence did")
	}
	if err := stream.Close(); err != nil {
		t.Errorf("a second Close: %v", err)
	}

	// Leaving a range over All early closes the stream the same way.
	returned = make(chan struct{})
	stream = llmclient.NewChunkStream(context.Background(), endless[llmclient.StreamingChunk](
		llmclient.TextDeltaChunk{Text: "again"}, returned))
	for _, err := range stream.All() {
		if err != nil {
			t.Fatalf("All: %v", err)
		}
		break
	}
	stopped(t, returned, "break in All")
}

// recovered runs f and gives what it panicked with, nil when it did not.
func recovered(f func()) (p any) {
	defer func() { p = recover() }()
	f()
	return nil
}

func TestCallerChunkStreamPanicReachesTheConsumer(t *testing.T) {
	// A panic while the consumer waits for the chunk is raised again by Next, as iter.Pull2's next does.
	stream := llmclient.NewChunkStream(context.Background(), func(yield func(llmclient.StreamingChunk, error) bool) {
		if yield(llmclient.TextDeltaChunk{Text: "first"}, nil) {
			panic("boom")
		}
	})
	if _, ok, err := stream.Next(); !ok || err != nil {
		t.Fatalf("Next: %v, %v", ok, err)
	}
	if p := recovered(func() { _, _, _ = stream.Next() }); p != "boom" {
		t.Fatalf("Next panicked with %v, want boom", p)
	}
	if p := recovered(func() { _ = stream.Close() }); p != nil {
		t.Errorf("Close after Next raised the panic panicked again: %v", p)
	}

	// A sequence that yields after yield returned false panics (the runtime's check of a range over a function)
	// once the consumer has stopped reading: Close raises it, as iter.Pull2's stop does.
	stream = llmclient.NewChunkStream(context.Background(), func(yield func(llmclient.StreamingChunk, error) bool) {
		for {
			yield(llmclient.TextDeltaChunk{Text: "again"}, nil)
		}
	})
	if _, ok, err := stream.Next(); !ok || err != nil {
		t.Fatalf("Next: %v, %v", ok, err)
	}
	if recovered(func() { _ = stream.Close() }) == nil {
		t.Fatal("Close did not raise the sequence's panic")
	}
}

func TestCallerChunkStreamCancelled(t *testing.T) {
	// Cancelled while the sequence waits: Next gives cancelled, and the sequence returns.
	ctx, cancel := context.WithCancel(context.Background())
	returned := make(chan struct{})
	stream := llmclient.NewChunkStream(ctx, blocked[llmclient.StreamingChunk](
		ctx, llmclient.TextDeltaChunk{Text: "first"}, returned))
	if _, ok, err := stream.Next(); !ok || err != nil {
		t.Fatalf("Next: %v, %v", ok, err)
	}
	time.AfterFunc(10*time.Millisecond, cancel)
	if _, ok, err := stream.Next(); ok || !isKind(err, llmclient.ErrKindCancelled) {
		t.Fatalf("Next after cancel: %v, %v", ok, err)
	}
	stopped(t, returned, "cancel")
	if err := stream.Close(); err != nil {
		t.Errorf("Close after cancel: %v", err)
	}

	// Cancelled before a chunk is read: cancelled wins over a chunk that is ready, through CollectStream too.
	ctx, cancel = context.WithCancel(context.Background())
	cancel()
	returned = make(chan struct{})
	stream = llmclient.NewChunkStream(ctx, endless[llmclient.StreamingChunk](llmclient.TextDeltaChunk{Text: "x"}, returned))
	if _, err := llmclient.CollectStream(stream, nil); !isKind(err, llmclient.ErrKindCancelled) {
		t.Fatalf("CollectStream after cancel: %v", err)
	}
	stopped(t, returned, "cancel before the first chunk")
}

func TestCallerSpeechStream(t *testing.T) {
	ctx := context.Background()
	model := "voice-1"
	audio := []llmclient.SpeechChunk{
		llmclient.SpeechAudioChunk{Data: []byte{1, 2}, MediaType: "audio/pcm"},
		llmclient.SpeechAudioChunk{Data: []byte{3}, MediaType: "audio/pcm"},
		llmclient.SpeechEndChunk{Model: &model},
	}
	provider := &doubleProvider{speech: func(yield func(llmclient.SpeechChunk, error) bool) {
		for _, chunk := range audio {
			if !yield(chunk, nil) {
				return
			}
		}
	}}
	generator, ok := provider.SpeechGenerator()
	if !ok {
		t.Fatal("the double has a SpeechGenerator")
	}
	stream, err := generator.GenerateSpeechStream(ctx, llmclient.SpeechRequest{Model: model, Input: "hi"})
	if err != nil {
		t.Fatalf("GenerateSpeechStream: %v", err)
	}
	var data []byte
	var ended bool
	for chunk, err := range stream.All() {
		if err != nil {
			t.Fatalf("All: %v", err)
		}
		switch c := chunk.(type) {
		case llmclient.SpeechAudioChunk:
			data = append(data, c.Data...)
		case llmclient.SpeechEndChunk:
			ended = *c.Model == model
		}
	}
	if !slices.Equal(data, []byte{1, 2, 3}) || !ended {
		t.Errorf("audio %v, ended %v", data, ended)
	}
}

// speechStreamFirstChunk is the chunk the speech stream tests that stop early begin with.
var speechStreamFirstChunk = llmclient.SpeechAudioChunk{Data: []byte{1, 2}, MediaType: "audio/pcm"}

func TestCallerSpeechStreamCloseStopsTheSequence(t *testing.T) {
	// Close after the first chunk stops the sequence.
	returned := make(chan struct{})
	stream := llmclient.NewSpeechStream(context.Background(), endless[llmclient.SpeechChunk](speechStreamFirstChunk, returned))
	if _, ok, err := stream.Next(); !ok || err != nil {
		t.Fatalf("Next: %v, %v", ok, err)
	}
	if err := stream.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	select {
	case <-returned:
	default:
		t.Fatal("Close returned before the sequence did")
	}
}

func TestCallerSpeechStreamCancelled(t *testing.T) {
	// Cancelled while the sequence waits.
	cctx, cancel := context.WithCancel(context.Background())
	returned := make(chan struct{})
	stream := llmclient.NewSpeechStream(cctx, blocked[llmclient.SpeechChunk](cctx, speechStreamFirstChunk, returned))
	if _, ok, err := stream.Next(); !ok || err != nil {
		t.Fatalf("Next: %v, %v", ok, err)
	}
	time.AfterFunc(10*time.Millisecond, cancel)
	if _, ok, err := stream.Next(); ok || !isKind(err, llmclient.ErrKindCancelled) {
		t.Fatalf("Next after cancel: %v, %v", ok, err)
	}
	stopped(t, returned, "speech cancel")
}

// The zero value is not a stream: every method fails closed with configuration instead of panicking.
func TestZeroValueChunkStreamsFailClosed(t *testing.T) {
	chats := map[string]*llmclient.ChunkStream{
		"zero ChunkStream":       {},
		"nil ChunkStream":        nil,
		"ChunkStream of nothing": llmclient.NewChunkStream(context.Background(), nil),
	}
	for name, stream := range chats {
		if _, ok, err := stream.Next(); ok || !isKind(err, llmclient.ErrKindConfiguration) {
			t.Errorf("%s: Next gave %v, %v", name, ok, err)
		}
		for _, err := range stream.All() {
			if !isKind(err, llmclient.ErrKindConfiguration) {
				t.Errorf("%s: All gave %v", name, err)
			}
		}
		if err := stream.Close(); !isKind(err, llmclient.ErrKindConfiguration) {
			t.Errorf("%s: Close gave %v", name, err)
		}
		if _, err := llmclient.CollectStream(stream, nil); !isKind(err, llmclient.ErrKindConfiguration) {
			t.Errorf("%s: CollectStream gave %v", name, err)
		}
	}
}

// The zero value is not a stream: every method fails closed with configuration instead of panicking.
func TestZeroValueSpeechStreamsFailClosed(t *testing.T) {
	speeches := map[string]*llmclient.SpeechStream{
		"zero SpeechStream":       {},
		"nil SpeechStream":        nil,
		"SpeechStream of nothing": llmclient.NewSpeechStream(context.Background(), nil),
	}
	for name, stream := range speeches {
		if _, ok, err := stream.Next(); ok || !isKind(err, llmclient.ErrKindConfiguration) {
			t.Errorf("%s: Next gave %v, %v", name, ok, err)
		}
		for _, err := range stream.All() {
			if !isKind(err, llmclient.ErrKindConfiguration) {
				t.Errorf("%s: All gave %v", name, err)
			}
		}
		if err := stream.Close(); !isKind(err, llmclient.ErrKindConfiguration) {
			t.Errorf("%s: Close gave %v", name, err)
		}
	}
}

// The example of docs/guide/go.md ("A provider you write yourself"), run: it embeds NoCalls and defines beside it
// the one call interface it has, its Chat.
type scripted struct {
	llmclient.NoCalls
	chunks []llmclient.StreamingChunk
}

func (p *scripted) Close() error                         { return nil }
func (p *scripted) Name() string                         { return "scripted" }
func (p *scripted) Kind() llmclient.ProviderKind         { return llmclient.ProviderKindOpenAICompatible }
func (p *scripted) AuthMode() llmclient.ProviderAuthMode { return llmclient.AuthModeUnspecified }
func (p *scripted) ListModels(context.Context) ([]llmclient.ModelInfo, error) {
	return nil, errors.New("not used")
}
func (p *scripted) Chat() (llmclient.Chat, bool) { return scriptedChat{p.chunks}, true }

// scriptedChat streams its chunks to every request.
type scriptedChat struct {
	chunks []llmclient.StreamingChunk
}

func (c scriptedChat) Capabilities() llmclient.ChatCapabilitySet {
	return llmclient.NewChatCapabilitySet(llmclient.CapabilityStreaming)
}
func (c scriptedChat) MinOutputTokens() uint32 { return 1 }
func (c scriptedChat) Dispatch(context.Context, llmclient.LlmRequest) (*llmclient.LlmResponse, error) {
	return nil, errors.New("not used")
}
func (c scriptedChat) DispatchStream(ctx context.Context, _ llmclient.LlmRequest) (*llmclient.ChunkStream, error) {
	return llmclient.NewChunkStream(ctx, func(yield func(llmclient.StreamingChunk, error) bool) {
		for _, chunk := range c.chunks {
			if !yield(chunk, nil) {
				return
			}
		}
	}), nil
}

func ExampleNewChunkStream() {
	ctx := context.Background()
	var provider llmclient.Provider = &scripted{chunks: []llmclient.StreamingChunk{
		llmclient.TextDeltaChunk{Text: "PONG"},
		llmclient.MessageDeltaChunk{FinishReason: llmclient.FinishReasonEndTurn{}},
	}}
	chat, ok := provider.Chat()
	if !ok {
		fmt.Println("no chat")
		return
	}
	stream, err := chat.DispatchStream(ctx, llmclient.LlmRequest{Model: "m", MaxTokens: 16})
	if err != nil {
		fmt.Println(err)
		return
	}
	reply, err := llmclient.CollectStream(stream, nil)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(reply.Text())
	// Output: PONG
}
