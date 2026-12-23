// The load check's client in Go. README.md says what every client does.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"strconv"
	"strings"
	"sync"

	llm "github.com/descoped/llm-client/go"
)

func call(chat llm.Chat, scenario string) (string, error) {
	// Only this scenario cancels: in every other one, closing the stream has to let go of the request by itself.
	ctx, cancel := context.Background(), func() {}
	if scenario == "cancel" {
		ctx, cancel = context.WithCancel(ctx)
		defer cancel()
	}
	request := llm.LlmRequest{Model: "m", MaxTokens: 16, Messages: []llm.Message{llm.UserMessage("a")}}
	switch scenario {
	case "unary", "sequential", "refused":
		_, err := chat.Dispatch(ctx, request)
		return "ok", err
	}
	stream, err := chat.DispatchStream(ctx, request)
	if err != nil {
		return "", err
	}
	defer stream.Close()
	if scenario == "stream" {
		_, err := llm.CollectStream(stream, nil)
		return "ok", err
	}
	for {
		chunk, more, err := stream.Next()
		if err != nil || !more {
			return "ok", err
		}
		if _, text := chunk.(llm.TextDeltaChunk); !text {
			continue
		}
		switch scenario {
		case "close":
			return "closed", nil
		case "cancel":
			cancel()
		}
	}
}

func outcome(chat llm.Chat, scenario string) string {
	result, err := call(chat, scenario)
	if failure, ok := errors.AsType[*llm.LlmProviderError](err); ok {
		return string(failure.Kind)
	}
	if err != nil {
		return err.Error()
	}
	return result
}

func main() {
	pem, err := os.ReadFile(os.Args[2])
	if err != nil {
		log.Fatal(err)
	}
	authority := string(pem)
	for _, item := range os.Args[3:] {
		scenario, number, _ := strings.Cut(item, ":")
		calls, err := strconv.Atoi(number)
		if err != nil {
			log.Fatal(err)
		}
		options := llm.DefaultClientOptions()
		options.RetryPolicy = llm.NoRetry{}
		options.TrustAnchorsPEM = &authority
		provider, err := llm.OpenAICompatible(os.Args[1]+"/go/"+scenario, "", llm.WithClientOptions(options))
		if err != nil {
			log.Fatal(err)
		}
		defer provider.Close()
		chat, _ := provider.Chat()

		var mu sync.Mutex
		var running sync.WaitGroup
		outcomes := map[string]int{}
		one := func() {
			result := outcome(chat, scenario)
			mu.Lock()
			defer mu.Unlock()
			outcomes[result]++
		}
		one()
		for range calls - 1 {
			if scenario == "sequential" {
				one()
			} else {
				running.Go(one)
			}
		}
		running.Wait()
		_ = json.NewEncoder(os.Stdout).Encode(map[string]any{"scenario": scenario, "outcomes": outcomes})
	}
	fmt.Println("done")
	_, _ = io.Copy(io.Discard, os.Stdin)
}
