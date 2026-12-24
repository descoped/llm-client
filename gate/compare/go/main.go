// The comparison's client in Go. README.md says what every client does.
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"os"

	llmclient "github.com/descoped/llm-client/go"
)

type testCase struct {
	ID        string `json:"id"`
	Operation string `json:"operation"`
	Profile   struct {
		ID             string                    `json:"id"`
		Kind           llmclient.ProviderKind    `json:"kind"`
		BaseURLSuffix  string                    `json:"base_url_suffix"`
		APIVersion     *string                   `json:"api_version"`
		Deployment     *string                   `json:"deployment"`
		ReasoningField *llmclient.ReasoningField `json:"reasoning_field"`
	} `json:"profile"`
	Key     *string         `json:"key"`
	Request json.RawMessage `json:"request"`
}

type report struct {
	ID     string `json:"id"`
	Result any    `json:"result,omitempty"`
	Error  error  `json:"error,omitempty"`
	Crash  string `json:"crash,omitempty"`
	Chunks []any  `json:"chunks"`
	Events []any  `json:"events"`
}

func (r *report) OnAttemptEnd(_ context.Context, event llmclient.AttemptEndEvent) {
	r.Events = append(r.Events, event)
}

func (r *report) OnCallEnd(_ context.Context, event llmclient.CallEndEvent) {
	r.Events = append(r.Events, event)
}

// send decodes the request and makes the call with it.
func send[Request, Response any](data []byte, call func(context.Context, Request) (Response, error)) (any, error) {
	var request Request
	if err := json.Unmarshal(data, &request); err != nil {
		return nil, llmclient.NewConfigurationError(err.Error())
	}
	return call(context.Background(), request)
}

func (r *report) call(provider llmclient.Provider, item testCase) (any, error) {
	switch item.Operation {
	case "unary":
		chat, _ := provider.Chat()
		return send(item.Request, chat.Dispatch)
	case "stream":
		chat, _ := provider.Chat()
		return send(item.Request, func(ctx context.Context, request llmclient.LlmRequest) (any, error) {
			stream, err := chat.DispatchStream(ctx, request)
			if err != nil {
				return nil, err
			}
			return llmclient.CollectStream(stream, func(chunk llmclient.StreamingChunk) {
				r.Chunks = append(r.Chunks, chunk)
			})
		})
	case "embed":
		embedder, _ := provider.Embedder()
		return send(item.Request, embedder.Embed)
	case "decide":
		decider, _ := provider.Decider()
		return send(item.Request, decider.Decide)
	case "transcribe":
		transcriber, _ := provider.Transcriber()
		return send(item.Request, transcriber.Transcribe)
	case "generate_image":
		images, _ := provider.ImageGenerator()
		return send(item.Request, images.GenerateImage)
	case "generate_speech":
		speech, _ := provider.SpeechGenerator()
		return send(item.Request, speech.GenerateSpeech)
	case "generate_speech_stream":
		speech, _ := provider.SpeechGenerator()
		return send(item.Request, func(ctx context.Context, request llmclient.SpeechRequest) (any, error) {
			stream, err := speech.GenerateSpeechStream(ctx, request)
			if err != nil {
				return nil, err
			}
			defer stream.Close()
			for {
				chunk, more, err := stream.Next()
				if err != nil || !more {
					return nil, err
				}
				r.Chunks = append(r.Chunks, chunk)
			}
		})
	case "list_models":
		return provider.ListModels(context.Background())
	default:
		return nil, fmt.Errorf("unknown operation %s", item.Operation)
	}
}

func (r *report) run(item testCase, url string) {
	defer func() {
		if panicked := recover(); panicked != nil {
			r.Crash = fmt.Sprint(panicked)
		}
	}()
	result, err := func() (any, error) {
		baseURL := url + "/" + item.ID + item.Profile.BaseURLSuffix
		profile, err := llmclient.NewProviderProfile(llmclient.ProviderProfileParams{
			ID:             item.Profile.ID,
			Kind:           item.Profile.Kind,
			BaseURL:        &baseURL,
			APIVersion:     item.Profile.APIVersion,
			Deployment:     item.Profile.Deployment,
			ReasoningField: item.Profile.ReasoningField,
		})
		if err != nil {
			return nil, err
		}
		var credential *llmclient.ProviderCredential
		if item.Key != nil {
			if credential, err = llmclient.NewAPIKeyCredential(*item.Key); err != nil {
				return nil, err
			}
		}
		options := llmclient.DefaultClientOptions()
		options.Observer = r
		options.RetryPolicy = llmclient.NoRetry{}
		provider, err := llmclient.CreateProvider(profile, credential, options)
		if err != nil {
			return nil, err
		}
		defer provider.Close()
		return r.call(provider, item)
	}()
	var failed *llmclient.LlmProviderError
	switch {
	case err == nil:
		r.Result = result
	case errors.As(err, &failed):
		r.Error = failed
	default:
		r.Crash = err.Error()
	}
}

func main() {
	file, err := os.Open(os.Args[2])
	if err != nil {
		log.Fatal(err)
	}
	lines := bufio.NewReader(file)
	reports := json.NewEncoder(os.Stdout)
	for cases := json.NewDecoder(lines); cases.More(); {
		var item testCase
		if err := cases.Decode(&item); err != nil {
			log.Fatal(err)
		}
		r := &report{ID: item.ID, Chunks: []any{}, Events: []any{}}
		r.run(item, os.Args[1])
		if err := reports.Encode(r); err != nil {
			log.Fatal(item.ID, ": ", err)
		}
	}
}
