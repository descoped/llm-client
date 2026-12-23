package llmclient

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func allDecisionCapabilities() DecisionCapabilities {
	return systemOneDecider{}.Capabilities()
}

func textDecision(questions ...Question) DecisionRequest {
	return DecisionRequest{Model: "m", State: TextState{Text: "state"}, Questions: questions}
}

func requireDecisionErrorKind(t *testing.T, err error, kind LlmProviderErrorKind) *LlmProviderError {
	t.Helper()
	var pe *LlmProviderError
	if !errors.As(err, &pe) || pe.Kind != kind {
		t.Fatalf("expected %s, got %v", kind, err)
	}
	return pe
}

func TestDecisionRequestJSONForm(t *testing.T) {
	req := textDecision(
		ChoiceQuestion{ID: "topic", Instructions: "About?", Options: []ChoiceOption{{Name: "a", Description: new("A")}, {Name: "b"}}},
		YesNoQuestion{ID: "refund", Instructions: "Refund?", TrueMeans: new("yes")},
		ScoreQuestion{ID: "urgency", Instructions: "Urgent?", Levels: []string{"low", "high"}},
	)
	got, err := json.Marshal(req)
	if err != nil {
		t.Fatal(err)
	}
	want := `{"model":"m","state":{"kind":"text","text":"state"},"questions":[` +
		`{"kind":"choice","id":"topic","instructions":"About?","options":[{"name":"a","description":"A"},{"name":"b"}]},` +
		`{"kind":"yes_no","id":"refund","instructions":"Refund?","true_means":"yes"},` +
		`{"kind":"score","id":"urgency","instructions":"Urgent?","levels":["low","high"]}]}`
	if string(got) != want {
		t.Fatalf("got %s", got)
	}
	var back DecisionRequest
	if err := json.Unmarshal(got, &back); err != nil {
		t.Fatal(err)
	}
	if again, _ := json.Marshal(back); string(again) != want {
		t.Fatalf("round trip: %s", again)
	}
	if err := CheckDecisionRequest(req, allDecisionCapabilities()); err != nil {
		t.Fatal(err)
	}
}

func TestDecisionStateOfPartsJSONForm(t *testing.T) {
	want := `{"kind":"parts","parts":[{"kind":"text","text":"a"},{"kind":"json","value":{"b":1}},` +
		`{"kind":"image","source":{"kind":"base64","media_type":"image/png","data":"iVBORw0KGgo="}}]}`
	got, err := json.Marshal(PartsState{Parts: []StatePart{
		TextPart{Text: "a"},
		JSONPart{Value: map[string]any{"b": 1}},
		ImagePart{Source: Base64Source{MediaType: "image/png", Data: "iVBORw0KGgo="}},
	}})
	if err != nil || string(got) != want {
		t.Fatalf("got %s, %v", got, err)
	}
	back, err := UnmarshalDecisionState(got)
	if err != nil {
		t.Fatal(err)
	}
	if again, _ := json.Marshal(back); string(again) != want {
		t.Fatalf("round trip: %s", again)
	}
}

func TestDecisionStateDepthCountsContainersOnly(t *testing.T) {
	if depthExceeds(map[string]any{"a": json.Number("1")}, 1) {
		t.Fatal("a flat object is one level")
	}
	if !depthExceeds(map[string]any{"a": []any{}}, 1) {
		t.Fatal("an object holding an array is two levels")
	}
	if depthExceeds([]any{[]any{}, map[string]any{}}, 2) {
		t.Fatal("siblings do not add up")
	}
	deep := any([]any{})
	for range MaxStateDepth {
		deep = []any{deep}
	}
	if !depthExceeds(deep, MaxStateDepth) || depthExceeds(deep, MaxStateDepth+1) {
		t.Fatal("65 levels")
	}
}

func TestDecisionStructureIsCheckedBeforeCapabilities(t *testing.T) {
	none := DecisionCapabilities{QuestionTypes: NewQuestionTypeSet()}
	err := CheckDecisionRequest(textDecision(YesNoQuestion{ID: "a b", Instructions: "x"}), none)
	if pe := requireDecisionErrorKind(t, err, ErrKindConfiguration); !strings.Contains(pe.Error(), "question id") {
		t.Fatal(pe)
	}
	err = CheckDecisionRequest(textDecision(YesNoQuestion{ID: "ab", Instructions: "x"}), none)
	if pe := requireDecisionErrorKind(t, err, ErrKindConfiguration); !strings.Contains(pe.Error(), "no yes_no questions") {
		t.Fatal(pe)
	}
	noParts := allDecisionCapabilities()
	for message, parts := range map[string][]StatePart{
		"at least one part":      nil,
		"no state made of parts": {TextPart{Text: "x"}},
	} {
		req := textDecision(YesNoQuestion{ID: "a", Instructions: "x"})
		req.State = PartsState{Parts: parts}
		err = CheckDecisionRequest(req, noParts)
		if pe := requireDecisionErrorKind(t, err, ErrKindConfiguration); !strings.Contains(pe.Error(), message) {
			t.Fatal(pe)
		}
	}
}

// Go only: a nil or pointer variant, and a JSON state encoding/json cannot write, are refused as configuration.
func TestDecisionRequestRefusesWhatIsNoValue(t *testing.T) {
	yesNo := YesNoQuestion{ID: "a", Instructions: "x"}
	for name, req := range map[string]DecisionRequest{
		"nil state":        {Model: "m", Questions: []Question{yesNo}},
		"pointer state":    {Model: "m", State: &TextState{Text: "s"}, Questions: []Question{yesNo}},
		"nil question":     {Model: "m", State: TextState{Text: "s"}, Questions: []Question{nil}},
		"pointer question": {Model: "m", State: TextState{Text: "s"}, Questions: []Question{&yesNo}},
		"NaN in the state": {Model: "m", State: JSONState{Value: []any{math.NaN()}}, Questions: []Question{yesNo}},
		"a huge number":    {Model: "m", State: JSONState{Value: []any{json.Number("1e400")}}, Questions: []Question{yesNo}},
		"nil part":         {Model: "m", State: PartsState{Parts: []StatePart{nil}}, Questions: []Question{yesNo}},
		"pointer part":     {Model: "m", State: PartsState{Parts: []StatePart{&TextPart{Text: "s"}}}, Questions: []Question{yesNo}},
		"nil source":       {Model: "m", State: PartsState{Parts: []StatePart{ImagePart{}}}, Questions: []Question{yesNo}},
		"pointer source":   {Model: "m", State: PartsState{Parts: []StatePart{ImagePart{Source: &URLSource{URL: "u"}}}}, Questions: []Question{yesNo}},
		"NaN in a part":    {Model: "m", State: PartsState{Parts: []StatePart{JSONPart{Value: []any{math.NaN()}}}}, Questions: []Question{yesNo}},
		"a channel":        {Model: "m", State: JSONState{Value: map[string]any{"c": make(chan int)}}, Questions: []Question{yesNo}},
	} {
		t.Run(name, func(t *testing.T) {
			err := CheckDecisionRequest(req, openAIDecider{}.Capabilities())
			requireDecisionErrorKind(t, err, ErrKindConfiguration)
			if strings.Contains(err.Error(), "unknown") {
				t.Fatal(err)
			}
		})
	}
	// A struct is written as an object, so it is a state.
	req := DecisionRequest{Model: "m", State: JSONState{Value: struct{ N int }{1}}, Questions: []Question{yesNo}}
	if err := CheckDecisionRequest(req, allDecisionCapabilities()); err != nil {
		t.Fatal(err)
	}
}

func TestDecideCallUsageLeavesAbsentCountsOut(t *testing.T) {
	cached := uint64(2)
	usage := decideCallUsage(&DecisionResponse{Usage: &DecisionUsage{InputTokens: 7, CachedInputTokens: &cached}})
	if *usage.InputTokens != 7 || usage.OutputTokens != nil || *usage.CachedTokens != 2 {
		t.Fatalf("%+v", usage)
	}
	if decideCallUsage(&DecisionResponse{}) != nil {
		t.Fatal("no usage, no count")
	}
}

func TestOnlyKindsWithADeciderReadADecision(t *testing.T) {
	req := textDecision(YesNoQuestion{ID: "a", Instructions: "x"})
	for _, kind := range AllProviderKinds() {
		_, err := ParseDecision(kind, req, []byte("{}"))
		switch kind {
		case ProviderKindSystemOne, ProviderKindOpenRouter, ProviderKindOpenAI:
			requireDecisionErrorKind(t, err, ErrKindParse)
		case ProviderKindOpenAICompatible, ProviderKindGemini, ProviderKindAnthropic:
			requireDecisionErrorKind(t, err, ErrKindConfiguration)
		}
	}
}

func encodedSystemOneBody(req DecisionRequest, preferences any) ([]byte, error) {
	body, err := systemOneBody(req, preferences)
	if err != nil {
		return nil, err
	}
	return attemptBody(body, "System One request")
}

func TestSystemOneBodyKeepsTheOrderOfQuestionsAndOptions(t *testing.T) {
	req := textDecision(
		ScoreQuestion{ID: "z", Instructions: "x", Levels: []string{"low", "high"}},
		ChoiceQuestion{ID: "b", Instructions: "x", Options: []ChoiceOption{{Name: "zeta"}, {Name: "alpha", Description: new("A")}}},
		YesNoQuestion{ID: "a", Instructions: "x"},
	)
	body, err := encodedSystemOneBody(req, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := `{"model":"m","questions":{"z":{"criteria":["low","high"],"instructions":"x","type":"score"},` +
		`"b":{"criteria":{"zeta":null,"alpha":"A"},"instructions":"x","type":"choice"},` +
		`"a":{"instructions":"x","type":"noul"}},"state":"state"}`
	if string(body) != want {
		t.Fatalf("got %s", body)
	}
	req.ProviderOptions = map[string]any{"questions": map[string]any{
		"b": map[string]any{"criteria": map[string]any{"beta": "B"}}, "y": map[string]any{},
	}}
	body, err = encodedSystemOneBody(req, map[string]any{"sort": "price"})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(body), `"criteria":{"zeta":null,"alpha":"A","beta":"B"}`) ||
		!strings.Contains(string(body), `"type":"noul"},"y":{}}`) ||
		!strings.Contains(string(body), `"provider":{"sort":"price"}`) {
		t.Fatalf("got %s", body)
	}
}

func TestSystemOneErrorTextReadsEachShape(t *testing.T) {
	for _, c := range []struct{ body, text string }{
		{`{"detail":"bad"}`, "bad"},
		{`{"detail":[{"loc":["body",0],"msg":"m1"},{"loc":[],"msg":"m2"},{"msg":7}]}`, "body.0: m1; m2"},
		{`{"detail":[{"loc":["body",1.5],"msg":"m"}]}`, "m"},
		{`{"detail":{"code":"c","message":"m"}}`, "c: m"},
		{`{"detail":{"reason":"r"}}`, `{"reason":"r"}`},
		{`{"error":{"code":500,"message":"m","type":"server_error"}}`, "server_error: m"},
		{`{"object":"error","message":"m","type":"","code":400}`, "m"},
		{`{"error":"plain"}`, "plain"},
		{`{"detail":[{"loc":["a"]}],"error":"e"}`, "e"},
		{"Bad Gateway", "Bad Gateway"},
	} {
		if got := systemOneErrorText([]byte(c.body)); got != c.text {
			t.Errorf("%s: got %q, want %q", c.body, got, c.text)
		}
	}
}

func TestSystemOneOverContextIsKeyedOnTheTextNotTheStatus(t *testing.T) {
	for _, c := range []struct {
		status int
		body   string
	}{
		{400, `{"detail":{"code":"max_tokens_exceeded","message":"m"}}`},
		{500, `{"error":{"message":"input (9 tokens) is too large to process"}}`},
		{400, `{"error":"The prompt is longer than the context length"}`},
		{400, `{"error":{"message":"question 'q': 9 prompt tokens exceed max_num_batched_tokens=8","type":"BadRequestError","code":400}}`},
	} {
		err := classifySystemOneError(errorResponse{status: c.status, body: []byte(c.body), kind: ProviderKindSystemOne}, "m")
		if pe := requireDecisionErrorKind(t, err, ErrKindContextExceeded); pe.Model != "m" {
			t.Fatal(pe)
		}
	}
	err := classifySystemOneError(errorResponse{status: 429, body: []byte(`{"detail":"max_tokens_exceeded"}`),
		kind: ProviderKindSystemOne}, "m")
	requireDecisionErrorKind(t, err, ErrKindRateLimited)
}

func TestDecodeUniqueKeysRefusesAKeyGivenTwiceAtAnyDepth(t *testing.T) {
	if _, err := decodeUniqueKeys([]byte(`{"a":[{"b":1,"b":2}]}`)); err == nil {
		t.Fatal("a key twice was read")
	}
	for _, bad := range []string{`{"a":1}x`, `{"a":1e400}`, "{\"a\":\"\xff\"}", `{"a":"\ud800"}`, `{"a":`} {
		if _, err := decodeUniqueKeys([]byte(bad)); err == nil {
			t.Fatalf("%q was read", bad)
		}
	}
	value, err := decodeUniqueKeys([]byte(`{"a":[{"b":1.5,"c":-2,"d":null,"e":true}]}`))
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := json.Marshal(value); string(got) != `{"a":[{"b":1.5,"c":-2,"d":null,"e":true}]}` {
		t.Fatalf("got %s", got)
	}
}

func TestParseDecisionRefusesABodyNestedTooDeepWithoutDescending(t *testing.T) {
	const levels = 8 << 20 // 16 MB of brackets, inside the body cap
	body := append(bytes.Repeat([]byte("["), levels), bytes.Repeat([]byte("]"), levels)...)
	req := textDecision(YesNoQuestion{ID: "a", Instructions: "x"})
	start := time.Now()
	_, err := ParseDecision(ProviderKindSystemOne, req, body)
	pe := requireDecisionErrorKind(t, err, ErrKindParse)
	if !strings.Contains(pe.Error(), "nested more than 64 levels deep") {
		t.Fatal(pe)
	}
	if elapsed := time.Since(start); elapsed > 5*time.Second {
		t.Fatalf("took %v", elapsed)
	}
}

func TestSystemOneFactoryGivesADeciderAndNothingElse(t *testing.T) {
	if _, err := SystemOne(""); err == nil {
		t.Fatal("a keyless provider of TypeSafe's was built")
	} else {
		requireDecisionErrorKind(t, err, ErrKindConfiguration)
	}
	local, err := SystemOne("", WithBaseURL("http://127.0.0.1:11434"))
	if err != nil {
		t.Fatal(err)
	}
	defer local.Close()
	if local.Kind() != ProviderKindSystemOne || local.AuthMode() != AuthModeUnspecified || local.Name() != "system-one" {
		t.Fatalf("%v", local)
	}
	if _, ok := local.Decider(); !ok {
		t.Fatal("no decider")
	}
	_, chat := local.Chat()
	_, embedder := local.Embedder()
	_, transcriber := local.Transcriber()
	_, images := local.ImageGenerator()
	_, speech := local.SpeechGenerator()
	if chat || embedder || transcriber || images || speech {
		t.Fatal("a system_one provider gives out only a decider")
	}
	hosted, err := SystemOne("ts-key")
	if err != nil {
		t.Fatal(err)
	}
	defer hosted.Close()
	if hosted.AuthMode() != AuthModeAPIKey {
		t.Fatal(hosted.AuthMode())
	}
	if _, err := SystemOne("ts-key", WithBaseURL("http://example.com")); err == nil {
		t.Fatal("plain http off loopback")
	}
}

func TestSystemOneCredentials(t *testing.T) {
	profile, err := NewProviderProfile(ProviderProfileParams{ID: "s", Kind: ProviderKindSystemOne})
	if err != nil {
		t.Fatal(err)
	}
	token, _ := NewOAuthBearerCredential("tok-canary")
	defer token.Close()
	p, err := NewSystemOneProvider(profile, token, ClientOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if p.AuthMode() != AuthModeOAuthBearer || string(p.authHeader.b) != "Bearer tok-canary" {
		t.Fatal("an oauth_bearer token is sent as a bearer token")
	}
	_ = p.Close()
	accessToken := "ya29.canary"
	adc, err := NewGCPADCCredential("p", "us-central1", &accessToken)
	if err != nil {
		t.Fatal(err)
	}
	defer adc.Close()
	_, err = NewSystemOneProvider(profile, adc, ClientOptions{})
	if pe := requireDecisionErrorKind(t, err, ErrKindConfiguration); strings.Contains(pe.Error(), "ya29.canary") {
		t.Fatal("the secret is in the error")
	}
}

// The secret is never shown, is wiped on Close, and a decider taken before Close refuses its calls after it.
func TestSystemOneSecretIsRedactedAndWipedOnClose(t *testing.T) {
	const key = "ts-redact-canary-4711"
	var hits atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { hits.Add(1) }))
	defer server.Close()
	p, err := SystemOne(key, WithBaseURL(server.URL))
	if err != nil {
		t.Fatal(err)
	}
	var logs strings.Builder
	slog.New(slog.NewTextHandler(&logs, nil)).Info("provider", "p", p)
	for _, shown := range []string{fmt.Sprintf("%v %+v %#v %s", p, p, p, p), logs.String()} {
		if strings.Contains(shown, key) {
			t.Fatal("the key is shown")
		}
	}
	if _, err := json.Marshal(p); err == nil {
		t.Fatal("a provider has no JSON form")
	}
	decider, _ := p.Decider()
	inner := p.(*SystemOneProvider)
	header := inner.authHeader.b
	_ = p.Close()
	if strings.Contains(string(header), key) {
		t.Fatal("the key is not wiped")
	}
	_, err = decider.Decide(context.Background(), textDecision(YesNoQuestion{ID: "a", Instructions: "x"}))
	requireDecisionErrorKind(t, err, ErrKindConfiguration)
	_, err = p.ListModels(context.Background())
	requireDecisionErrorKind(t, err, ErrKindConfiguration)
	if hits.Load() != 0 {
		t.Fatal("a closed provider called out")
	}
}

func TestSystemOneProviderHasNoChatPreflight(t *testing.T) {
	err := PreflightCheck(context.Background(), replayChat{}, ProviderKindSystemOne, AuthModeAPIKey,
		LlmRequest{Model: "m", MaxTokens: 16}, false)
	requireDecisionErrorKind(t, err, ErrKindConfiguration)
}

func TestOpenRouterAndOpenAIGiveOutADeciderBesideTheirChat(t *testing.T) {
	for name, build := range map[string]func(string, ...DirectOption) (Provider, error){
		"openrouter": OpenRouter, "openai": OpenAI,
	} {
		p, err := build("sk-canary")
		if err != nil {
			t.Fatal(err)
		}
		defer p.Close()
		if _, ok := p.Decider(); !ok {
			t.Fatalf("%s: no decider", name)
		}
		if _, ok := p.Chat(); !ok {
			t.Fatalf("%s: no chat", name)
		}
	}
	compatible, err := OpenAICompatible("http://127.0.0.1:8080", "")
	if err != nil {
		t.Fatal(err)
	}
	defer compatible.Close()
	if _, ok := compatible.Decider(); ok {
		t.Fatal("Chat Completions has no decider")
	}
}

func TestOpenRouterDecisionCarriesTheCostAndTheReceipt(t *testing.T) {
	req := textDecision(YesNoQuestion{ID: "q", Instructions: "Q?"})
	body := []byte(`{"model":"m-1","answers":{"q":{"type":"noul","noul":0.5}},` +
		`"usage":{"input_tokens":3,"cost":1.1e-7},"id":"gen-dec-1","provider":"P"}`)
	resp, err := parseOpenRouterDecision(req, body)
	if err != nil {
		t.Fatal(err)
	}
	route := resp.UpstreamRoute
	if route == nil || *route.SettledCostUSD != "0.00000011" || *route.ProviderReceipt != "gen-dec-1" {
		t.Fatalf("%+v", route)
	}
	if resp.Usage.Vendor["cost"] != json.Number("1.1e-7") || resp.Vendor["id"] != "gen-dec-1" {
		t.Fatalf("%+v %+v", resp.Usage.Vendor, resp.Vendor)
	}
	systemOne, err := parseSystemOneAnswer(req, body)
	if err != nil {
		t.Fatal(err)
	}
	if systemOne.UpstreamRoute != nil {
		t.Fatal("only the openrouter decider reads a route")
	}
}

func TestOpenRouterErrorMessageHoldsTheProviderText(t *testing.T) {
	raw := `{"error":{"message":"Provider returned error","code":400,"metadata":{"raw":` +
		`"{\"error\":{\"message\":\"9 prompt tokens exceed max_num_batched_tokens=8\"}}"}}}`
	if got := openRouterErrorMessage([]byte(raw)); got !=
		"Provider returned error: 9 prompt tokens exceed max_num_batched_tokens=8" {
		t.Fatal(got)
	}
	if got := openRouterErrorMessage([]byte("Bad Gateway")); got != "Bad Gateway" {
		t.Fatal(got)
	}
}

// The over-context message of OpenAI's decision route is read by decide alone: a chat's 400 with it stays a status.
func TestOpenAIDecisionOverContextIsNotTheChatsRule(t *testing.T) {
	r := errorResponse{status: 400, kind: ProviderKindOpenAI, body: []byte(
		`{"error":{"message":"Decision input exceeds the token limit.","type":"invalid_request_error","code":null}}`)}
	pe := requireDecisionErrorKind(t, classifyOpenAIDecisionError(r, "m"), ErrKindContextExceeded)
	if pe.Model != "m" {
		t.Fatal(pe)
	}
	requireDecisionErrorKind(t, classifyOpenAIDialect(r, "m"), ErrKindStatus)
}

// Go only: a state of Go types is checked and sent as the JSON encoding/json writes of it.
func TestOpenAIDecisionStateOfGoTypes(t *testing.T) {
	type order struct {
		ID int `json:"id"`
	}
	input, err := openAIDecisionInput(JSONState{Value: []order{{ID: 1}}})
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := json.Marshal(input); string(got) !=
		`[{"content":[{"data":[{"id":1}],"type":"input_json"}],"role":"user"}]` {
		t.Fatalf("got %s", got)
	}
	_, err = openAIDecisionInput(JSONState{Value: []int{1}})
	requireDecisionErrorKind(t, err, ErrKindConfiguration)
}
