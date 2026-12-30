package llmclient

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"maps"
	"math/big"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

func repoRoot(t *testing.T) string {
	t.Helper()
	_, file, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("cannot resolve caller path")
	}
	return filepath.Dir(filepath.Dir(file))
}

func loadJSONFile(t *testing.T, path string) map[string]any {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	m, err := decodeJSONMap(data)
	if err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
	return m
}

func startTCKServer(t *testing.T, root string) string {
	t.Helper()
	manifest := filepath.Join(root, "tck", "server", "Cargo.toml")
	bin := filepath.Join(root, "tck", "server", "target", "debug", "llm-client-tck-server")
	build := exec.Command("cargo", "build", "--quiet", "--locked", "--manifest-path", manifest)
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("cargo build tck/server failed: %v\n%s", err, string(out))
	}

	var cmd *exec.Cmd
	if _, err := os.Stat(bin); err == nil {
		cmd = exec.Command(bin, "--wire-dir", filepath.Join(root, "tck", "wire"), "--port", "0")
	} else {
		cmd = exec.Command("cargo", "run", "--quiet", "--locked", "--manifest-path", manifest, "--", "--wire-dir", filepath.Join(root, "tck", "wire"), "--port", "0")
	}
	cmd.Stderr = os.Stderr
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatalf("tck-server stdout pipe: %v", err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatalf("start tck-server: %v", err)
	}
	t.Cleanup(func() {
		if cmd.Process != nil {
			_ = cmd.Process.Kill()
		}
		_ = cmd.Wait()
	})

	reader := bufio.NewReader(stdout)
	line, err := reader.ReadString('\n')
	if err != nil {
		t.Fatalf("read TCK_SERVER_URL: %v", err)
	}
	trimmed := strings.TrimSpace(line)
	if !strings.HasPrefix(trimmed, "TCK_SERVER_URL=") {
		t.Fatalf("unexpected tck-server startup line: %q", line)
	}
	return strings.TrimPrefix(trimmed, "TCK_SERVER_URL=")
}

func parseTCKCredential(m map[string]any) (*ProviderCredential, error) {
	kind, _ := jsonString(m, "kind")
	switch kind {
	case "api_key":
		key, _ := jsonString(m, "key")
		return NewAPIKeyCredential(key)
	case "oauth_bearer":
		tok, _ := jsonString(m, "token")
		return NewOAuthBearerCredential(tok)
	case "gcp_adc":
		proj, _ := jsonString(m, "project")
		loc, _ := jsonString(m, "location")
		var tok *string
		if s, ok := jsonString(m, "access_token"); ok {
			tok = &s
		}
		return NewGCPADCCredential(proj, loc, tok)
	default:
		return nil, NewConfigurationError(fmt.Sprintf("unknown credential kind: %q", kind))
	}
}

// setMCPAuthorization gives the request's MCP servers the credentials the scenario names
// (mcp_authorization), which the JSON form of a request cannot hold. An entry with closed: true is
// closed once set; one with close_after_ms is closed that long after the call starts, which is now.
// The caller calls stop when the call ends, so a timer that has not fired yet is cancelled.
func setMCPAuthorization(req LlmRequest, auth any) (stop func(), err error) {
	var timers []*time.Timer
	stop = func() {
		for _, timer := range timers {
			timer.Stop()
		}
	}
	byName, _ := auth.(map[string]any)
	for name, value := range byName {
		server := findMCPServer(req, name)
		if server == nil {
			stop()
			return nil, fmt.Errorf("mcp_authorization names no server %q", name)
		}
		spec, _ := value.(map[string]any)
		credential, err := parseTCKCredential(spec)
		if err != nil {
			stop()
			return nil, fmt.Errorf("mcp_authorization: %w", err)
		}
		if closed, _ := spec["closed"].(bool); closed {
			if err := credential.Close(); err != nil {
				stop()
				return nil, fmt.Errorf("mcp_authorization: %w", err)
			}
		}
		if closeAfterMs, ok := jsonUint64(spec, "close_after_ms"); ok {
			timers = append(timers, time.AfterFunc(time.Duration(closeAfterMs)*time.Millisecond, func() { _ = credential.Close() }))
		}
		server.Authorization = credential
	}
	return stop, nil
}

// closeMCPAuthorization closes the credentials setMCPAuthorization gave the request's MCP servers.
func closeMCPAuthorization(req LlmRequest) {
	for _, tool := range req.ProviderTools {
		if mcp, ok := tool.(MCPTool); ok {
			for _, server := range mcp.Servers {
				if server.Authorization != nil {
					_ = server.Authorization.Close()
				}
			}
		}
	}
}

// findMCPServer is the request's MCP server of that name, nil when there is none.
func findMCPServer(req LlmRequest, name string) *MCPServer {
	for _, tool := range req.ProviderTools {
		if mcp, ok := tool.(MCPTool); ok {
			for i := range mcp.Servers {
				if mcp.Servers[i].Name == name {
					return &mcp.Servers[i]
				}
			}
		}
	}
	return nil
}

func canonicalEqual(a, b any) bool {
	ca, err1 := JcsCanonicalize(a)
	cb, err2 := JcsCanonicalize(b)
	return err1 == nil && err2 == nil && ca == cb
}

// recordTCKCase files a TCK case under passed when it ran as expected (err is nil), and otherwise logs
// why and files it under failed.
func recordTCKCase(t *testing.T, id string, err error, passed, failed *[]string) {
	t.Helper()
	if err != nil {
		t.Logf("FAIL %s: %v", id, err)
		*failed = append(*failed, id)
		return
	}
	*passed = append(*passed, id)
}

func runProfileVectors(t *testing.T, root string, passed, failed *[]string) {
	doc := loadJSONFile(t, filepath.Join(root, "tck", "vectors", "profile-validation.json"))
	cases, _ := jsonSlice(doc, "cases")
	for _, rawCase := range cases {
		c := rawCase.(map[string]any)
		id, _ := jsonString(c, "id")
		recordTCKCase(t, id, checkProfileVectorCase(c), passed, failed)
	}
}

// checkProfileVectorCase runs one profile-validation case: the profile parsed from its JSON form, then its
// normalized form or the error against the expected outcome.
func checkProfileVectorCase(c map[string]any) error {
	inputBytes, _ := marshalJSONNoEscape(c["input"])
	prof, err := ParseProviderProfileJSON(inputBytes)
	exp, _ := jsonMap(c, "expected")
	if wantOK, _ := jsonBool(exp, "ok"); wantOK {
		if err != nil {
			return fmt.Errorf("expected ok, got %v", err)
		}
		gotBytes, _ := json.Marshal(prof)
		gotMap, _ := decodeJSONMap(gotBytes)
		if !canonicalEqual(gotMap, exp["normalized"]) {
			return fmt.Errorf("normalized mismatch\ngot: %s\nexp: %v", string(gotBytes), exp["normalized"])
		}
		return nil
	}
	if err == nil {
		return fmt.Errorf("expected error, got ok %+v", prof)
	}
	var pe *ProfileError
	if !errors.As(err, &pe) {
		return fmt.Errorf("expected a *ProfileError, got %v", err)
	}
	wantKind, _ := jsonString(exp, "error_kind")
	fieldOK := true
	if wantField, hasField := jsonString(exp, "field"); hasField {
		fieldOK = (pe.Kind == ProfileErrUnknownField || pe.Kind == ProfileErrFieldNotHonoured) && pe.Field == wantField
	}
	if pe.KindStr() != wantKind || !fieldOK {
		return fmt.Errorf("error mismatch: got %+v, exp %v", pe, exp)
	}
	return nil
}

// optJSONString returns a pointer to the string at key, or nil when the key is absent.
func optJSONString(m map[string]any, key string) *string {
	if v, ok := jsonString(m, key); ok {
		return &v
	}
	return nil
}

func runCredentialVectors(t *testing.T, root string, passed, failed *[]string) {
	doc := loadJSONFile(t, filepath.Join(root, "tck", "vectors", "credential-redaction.json"))
	cases, _ := jsonSlice(doc, "cases")
	for _, rawCase := range cases {
		c := rawCase.(map[string]any)
		id, _ := jsonString(c, "id")
		recordTCKCase(t, id, checkCredentialVectorCase(t, id, c), passed, failed)
	}
}

// checkCredentialVectorCase runs one credential-redaction case of its kind: a case with a provider_kind
// creates a provider with the credential, one expected ok checks how the credential is shown, and the
// rest expect the credential refused.
func checkCredentialVectorCase(t *testing.T, id string, c map[string]any) error {
	exp, _ := jsonMap(c, "expected")
	credMap, _ := jsonMap(c, "credential")
	if pkStr, hasPK := jsonString(c, "provider_kind"); hasPK {
		return checkCredentialProviderCreation(t, id, c, ProviderKind(pkStr), credMap, exp)
	}
	if wantOK, _ := jsonBool(exp, "ok"); wantOK {
		return checkCredentialRedaction(credMap, exp)
	}
	_, err := parseTCKCredential(credMap)
	return checkCredentialRefusal(err, exp)
}

// checkCredentialProviderCreation creates a provider of the case's kind with the credential (none when the
// case has none): it must succeed when the case expects ok, else be refused as expected.
func checkCredentialProviderCreation(t *testing.T, id string, c map[string]any, kind ProviderKind, credMap, exp map[string]any) error {
	var cred *ProviderCredential
	if credMap != nil {
		parsed, err := parseTCKCredential(credMap)
		if err != nil {
			return fmt.Errorf("unexpected cred parse error: %v", err)
		}
		defer parsed.Close()
		cred = parsed
	}
	baseURL := optJSONString(c, "base_url")
	if baseURL == nil && kind == ProviderKindOpenAICompatible {
		u := "https://example.com"
		baseURL = &u
	}
	prof, err := NewProviderProfile(ProviderProfileParams{
		ID:         "tck-cred-check",
		Kind:       kind,
		BaseURL:    baseURL,
		APIVersion: optJSONString(c, "api_version"),
		Deployment: optJSONString(c, "deployment"),
	})
	if err != nil {
		t.Fatalf("%s: NewProviderProfile failed: %v", id, err)
	}
	opts := DefaultClientOptions()
	if co, hasCO := jsonMap(c, "client_options"); hasCO {
		applyTCKOpenRouterHeaders(co, &opts)
	}
	provider, err := CreateProvider(prof, cred, opts)
	wantOK, _ := jsonBool(exp, "ok")
	if err != nil {
		if wantOK {
			return fmt.Errorf("expected ok, the provider was refused as %s", providerErrorKindOf(err))
		}
		return checkCredentialRefusal(err, exp)
	}
	_ = provider.Close()
	if !wantOK {
		return fmt.Errorf("provider created, expected a refusal")
	}
	return nil
}

// applyTCKOpenRouterHeaders sets the OpenRouter attribution headers a case's client_options states.
func applyTCKOpenRouterHeaders(co map[string]any, opts *ClientOptions) {
	if v, ok := jsonString(co, "openrouter_referer"); ok {
		opts.OpenRouterReferer = &v
	}
	if v, ok := jsonString(co, "openrouter_title"); ok {
		opts.OpenRouterTitle = &v
	}
}

// checkCredentialRedaction checks how an accepted credential is shown: its auth mode, every text form
// (String, GoString, %+v, slog) exactly the redacted string and never the secret, and no JSON form.
// A failure never shows a form's text, which may hold the secret.
func checkCredentialRedaction(credMap, exp map[string]any) error {
	cred, err := parseTCKCredential(credMap)
	if err != nil {
		return fmt.Errorf("credential refused as %s, expected ok", providerErrorKindOf(err))
	}
	defer cred.Close()
	wantMode, _ := jsonString(exp, "auth_mode")
	if got := string(cred.AuthMode()); got != wantMode {
		return fmt.Errorf("auth mode: got %q, exp %q", got, wantMode)
	}
	if _, jsonErr := json.Marshal(cred); jsonErr == nil {
		return fmt.Errorf("the credential has a JSON form")
	}
	secret, _ := jsonString(exp, "must_not_contain")
	wantRedacted, _ := jsonString(exp, "redacted_string")
	for _, form := range []struct{ name, text string }{
		{"String", cred.String()},
		{"GoString", cred.GoString()},
		{"%+v", fmt.Sprintf("%+v", cred)},
		{"LogValue", cred.LogValue().String()},
	} {
		if form.text != wantRedacted || strings.Contains(form.text, secret) {
			return fmt.Errorf("the %s form is not %q or holds the secret", form.name, wantRedacted)
		}
	}
	return nil
}

// checkCredentialRefusal checks a refusal: an *LlmProviderError of the expected kind whose text keeps the
// secret out. A failure never shows the error's text, which may hold the secret.
func checkCredentialRefusal(err error, exp map[string]any) error {
	wantKind, _ := jsonString(exp, "error_kind")
	if got := providerErrorKindOf(err); got != wantKind {
		return fmt.Errorf("refusal: got %s, exp %q", got, wantKind)
	}
	if !refusalHidesSecret(err, exp) {
		return fmt.Errorf("the refusal's text holds the secret")
	}
	return nil
}

// providerErrorKindOf names an error's LlmProviderError kind, or what the error is when it is none.
func providerErrorKindOf(err error) string {
	var pe *LlmProviderError
	if !errors.As(err, &pe) {
		return fmt.Sprintf("%T", err)
	}
	return pe.KindStr()
}

// refusalHidesSecret reports whether a refused credential's error keeps the secret out of its text.
func refusalHidesSecret(err error, exp map[string]any) bool {
	secret, has := jsonString(exp, "must_not_contain")
	if !has {
		return true
	}
	for _, text := range []string{err.Error(), fmt.Sprintf("%v", err), fmt.Sprintf("%+v", err), fmt.Sprintf("%#v", err)} {
		if strings.Contains(text, secret) {
			return false
		}
	}
	return true
}

func runReconcileVectors(t *testing.T, root string, passed, failed *[]string) {
	doc := loadJSONFile(t, filepath.Join(root, "tck", "vectors", "catalog-reconciliation.json"))
	catBytes, _ := marshalJSONNoEscape(doc["catalog"])
	var catalog []ModelSpec
	if err := json.Unmarshal(catBytes, &catalog); err != nil {
		t.Fatalf("parse catalog: %v", err)
	}
	ids := func(raw any) []string {
		out := []string{}
		for _, v := range raw.([]any) {
			out = append(out, v.(string))
		}
		return out
	}
	cases, _ := jsonSlice(doc, "cases")
	for _, rawCase := range cases {
		c := rawCase.(map[string]any)
		id, _ := jsonString(c, "id")
		kind, _ := jsonString(c, "kind")
		var listed []ModelInfo
		for _, listedID := range ids(c["listed"]) {
			listed = append(listed, ModelInfo{ID: listedID})
		}
		got := ReconcileCatalog(ProviderKind(kind), catalog, listed)
		exp := c["expected"].(map[string]any)
		if slices.Equal(got.Uncataloged, ids(exp["uncataloged"])) &&
			slices.Equal(got.Unlisted, ids(exp["unlisted"])) {
			*passed = append(*passed, id)
		} else {
			t.Errorf("%s: got %+v", id, got)
			*failed = append(*failed, id)
		}
	}
}

func runRoutingVectors(t *testing.T, root string, passed, failed *[]string) {
	doc := loadJSONFile(t, filepath.Join(root, "tck", "vectors", "model-routing.json"))
	catBytes, _ := marshalJSONNoEscape(doc["catalog"])
	var catalog []ModelSpec
	if err := json.Unmarshal(catBytes, &catalog); err != nil {
		t.Fatalf("parse catalog: %v", err)
	}
	cases, _ := jsonSlice(doc, "cases")
	for _, rawCase := range cases {
		c := rawCase.(map[string]any)
		id, _ := jsonString(c, "id")
		recordTCKCase(t, id, checkRoutingVectorCase(t, id, c, catalog), passed, failed)
	}
}

// checkRoutingVectorCase runs one model-routing case: the operation it names (resolve_model_route when
// it names none) on the catalog and its profiles, then the route or the error against the expected
// outcome.
func checkRoutingVectorCase(t *testing.T, id string, c map[string]any, catalog []ModelSpec) error {
	model, _ := jsonString(c, "model")
	profiles := routingCaseProfiles(t, id, c)
	operation, hasOp := jsonString(c, "operation")
	if !hasOp {
		operation = "resolve_model_route"
	}
	var res ResolvedModelRoute
	var err error
	switch operation {
	case "resolve_model_route":
		res, err = ResolveModelRoute(model, catalog, profiles)
	case "refuse_ambiguous_routes":
		err = RefuseAmbiguousRoutes(catalog, profiles)
	default:
		t.Fatalf("%s: unknown model-routing operation %q", id, operation)
	}
	exp, _ := jsonMap(c, "expected")
	if wantOK, _ := jsonBool(exp, "ok"); !wantOK {
		return checkModelRouteError(err, exp)
	}
	if err != nil {
		return fmt.Errorf("expected ok, got %v", err)
	}
	if operation == "refuse_ambiguous_routes" {
		if _, hasPID := exp["profile_id"]; hasPID {
			return fmt.Errorf("refuse_ambiguous_routes resolves no route, the case expects profile_id")
		}
		return nil
	}
	wantPID, hasPID := jsonString(exp, "profile_id")
	wantCM, hasCM := jsonString(exp, "canonical_model")
	if !hasPID || !hasCM || res.ProfileID != wantPID || res.CanonicalModel != wantCM {
		return fmt.Errorf("route: got %+v, exp %v", res, exp)
	}
	return nil
}

// routingCaseProfiles are a model-routing case's profiles, parsed through their JSON form.
func routingCaseProfiles(t *testing.T, id string, c map[string]any) []*ProviderProfile {
	rawProfs, _ := jsonSlice(c, "profiles")
	profiles := make([]*ProviderProfile, 0, len(rawProfs))
	for _, rp := range rawProfs {
		b, _ := marshalJSONNoEscape(rp)
		p, err := ParseProviderProfileJSON(b)
		if err != nil {
			t.Fatalf("%s: parse profile: %v", id, err)
		}
		profiles = append(profiles, p)
	}
	return profiles
}

// checkModelRouteError compares a routing error with the expected one: its kind and model, and the
// providers or profiles its kind names.
func checkModelRouteError(err error, exp map[string]any) error {
	var re *ModelRouteError
	if !errors.As(err, &re) {
		return fmt.Errorf("expected a *ModelRouteError, got %v", err)
	}
	wantKind, _ := jsonString(exp, "error_kind")
	wantModel, _ := jsonString(exp, "model")
	if re.KindStr() != wantKind || re.Model != wantModel {
		return fmt.Errorf("route error: got %+v, exp %v", re, exp)
	}
	switch re.Kind {
	case RouteErrNotInCatalog:
		return nil
	case RouteErrNoConfiguredProvider:
		return sameRouteErrorNames("providers", re.Providers, exp)
	case RouteErrAmbiguousProvider:
		return sameRouteErrorNames("profiles", re.Profiles, exp)
	}
	return fmt.Errorf("unhandled ModelRouteErrorKind: %v", re.Kind)
}

// sameRouteErrorNames compares the names a routing error lists with exp[key].
func sameRouteErrorNames(key string, got []string, exp map[string]any) error {
	if want := toStringSlice(exp[key]); !slices.Equal(got, want) {
		return fmt.Errorf("%s: got %v, exp %v", key, got, want)
	}
	return nil
}

func toStringSlice(v any) []string {
	arr, ok := v.([]any)
	if !ok {
		return nil
	}
	out := make([]string, 0, len(arr))
	for _, item := range arr {
		if s, ok := item.(string); ok {
			out = append(out, s)
		}
	}
	return out
}

// sseGeneratedPushBytes is the push size for a generated SSE case (spec §8.1).
const sseGeneratedPushBytes = 65_536

// generatedSSEInput builds a generated SSE case: `lines` lines of `data: ` padded with `a` to
// `line_bytes` bytes, each followed by \n except the last when `terminated` is false.
func generatedSSEInput(generated map[string]any) []byte {
	lineBytes, _ := jsonUint64(generated, "line_bytes")
	lines, _ := jsonUint64(generated, "lines")
	terminated, _ := jsonBool(generated, "terminated")
	line := append([]byte("data: "), bytes.Repeat([]byte{'a'}, int(lineBytes)-6)...)
	var input []byte
	for i := range int(lines) {
		input = append(input, line...)
		if terminated || i+1 < int(lines) {
			input = append(input, '\n')
		}
	}
	return input
}

func runSSEVectors(t *testing.T, root string, passed, failed *[]string) {
	doc := loadJSONFile(t, filepath.Join(root, "tck", "vectors", "sse-parser.json"))
	cases, _ := jsonSlice(doc, "cases")
	for _, rawCase := range cases {
		c := rawCase.(map[string]any)
		id, _ := jsonString(c, "id")
		recordTCKCase(t, id, checkSSEVectorCase(t, id, c), passed, failed)
	}
}

// checkSSEVectorCase runs one sse-parser case: its pushes through one parser, then the events (or their
// data lengths) or the error against the expected outcome.
func checkSSEVectorCase(t *testing.T, id string, c map[string]any) error {
	exp, _ := jsonMap(c, "expected")
	wantOK, _ := jsonBool(exp, "ok")
	generated, isGenerated := jsonMap(c, "generated")
	pushes := sseVectorPushes(t, id, c, generated, isGenerated)
	// A generated case that expects an error must fail in a push, so Finish is not called.
	events, parseErr := parseSSEPushes(pushes, wantOK || !isGenerated)
	if !wantOK {
		if parseErr == nil {
			return fmt.Errorf("expected an error, got %d events", len(events))
		}
		wantKind, _ := jsonString(exp, "error_kind")
		if got := sseErrorToProviderError(parseErr).KindStr(); got != wantKind {
			return fmt.Errorf("error kind: got %q, exp %q", got, wantKind)
		}
		return nil
	}
	if parseErr != nil {
		return fmt.Errorf("expected ok, got %v", parseErr)
	}
	if wantLengths, hasLengths := jsonSlice(exp, "event_data_bytes"); hasLengths {
		return sameSSEEventDataLengths(events, wantLengths)
	}
	return sameSSEEvents(events, exp)
}

// sseVectorPushes are the byte pushes of an sse-parser case: a generated input cut into
// sseGeneratedPushBytes pieces, or the case's chunks, joined and cut again into push_bytes pieces when
// the case states it.
func sseVectorPushes(t *testing.T, id string, c, generated map[string]any, isGenerated bool) [][]byte {
	if isGenerated {
		return slices.Collect(slices.Chunk(generatedSSEInput(generated), sseGeneratedPushBytes))
	}
	var pushes [][]byte
	chunks, _ := jsonSlice(c, "chunks")
	for _, ch := range chunks {
		pushes = append(pushes, []byte(ch.(string)))
	}
	raw, ok := c["push_bytes"].(json.Number)
	if !ok {
		return pushes
	}
	size, err := raw.Int64()
	if err != nil {
		t.Fatalf("%s: push_bytes: %v", id, err)
	}
	return slices.Collect(slices.Chunk(slices.Concat(pushes...), int(size)))
}

// parseSSEPushes feeds the pushes to a new parser and, when finish is set, finishes it: the events it
// gave, up to the first error.
func parseSSEPushes(pushes [][]byte, finish bool) ([]SSEEvent, error) {
	parser := NewSSEParser()
	var events []SSEEvent
	for _, push := range pushes {
		evs, err := parser.PushBytes(push)
		if err != nil {
			return events, err
		}
		events = append(events, evs...)
	}
	if !finish {
		return events, nil
	}
	rem, err := parser.Finish()
	if err != nil {
		return events, err
	}
	return append(events, rem...), nil
}

// sameSSEEventDataLengths compares the length of each event's data with expected.event_data_bytes.
func sameSSEEventDataLengths(events []SSEEvent, wantLengths []any) error {
	got := make([]string, 0, len(events))
	for _, ev := range events {
		got = append(got, strconv.Itoa(len(ev.Data)))
	}
	want := make([]string, 0, len(wantLengths))
	for _, n := range wantLengths {
		want = append(want, n.(json.Number).String())
	}
	if !reflect.DeepEqual(got, want) {
		return fmt.Errorf("event data lengths: got %v, exp %v", got, want)
	}
	return nil
}

// sameSSEEvents compares the events with expected.events.
func sameSSEEvents(events []SSEEvent, exp map[string]any) error {
	expRaw, _ := jsonSlice(exp, "events")
	expEvs := make([]SSEEvent, 0, len(expRaw))
	for _, re := range expRaw {
		em := re.(map[string]any)
		d, _ := jsonString(em, "data")
		expEvs = append(expEvs, SSEEvent{Event: optJSONString(em, "event"), Data: d})
	}
	if !reflect.DeepEqual(events, expEvs) {
		return fmt.Errorf("events: got %+v, exp %+v", events, expEvs)
	}
	return nil
}

func runAggregatorVectors(t *testing.T, root string, passed, failed *[]string) {
	doc := loadJSONFile(t, filepath.Join(root, "tck", "vectors", "stream-aggregator.json"))
	cases, _ := jsonSlice(doc, "cases")
	for _, rawCase := range cases {
		c := rawCase.(map[string]any)
		id, _ := jsonString(c, "id")
		recordTCKCase(t, id, checkAggregatorVectorCase(t, id, c), passed, failed)
	}
}

// checkAggregatorVectorCase runs one stream-aggregator case: its chunks through one aggregator, then the
// response or the error against the expected outcome.
func checkAggregatorVectorCase(t *testing.T, id string, c map[string]any) error {
	exp, _ := jsonMap(c, "expected")
	rawChunks, _ := jsonSlice(c, "chunks")
	resp, aggErr := aggregateTCKChunks(t, id, rawChunks)
	if wantOK, _ := jsonBool(exp, "ok"); !wantOK {
		var ae *AggregatorError
		wantKind, _ := jsonString(exp, "error_kind")
		if !errors.As(aggErr, &ae) || ae.KindStr() != wantKind {
			return fmt.Errorf("expected error %q, got %v", wantKind, aggErr)
		}
		return nil
	}
	if aggErr != nil {
		return fmt.Errorf("expected ok, got %v", aggErr)
	}
	expBytes, _ := marshalJSONNoEscape(exp["response"])
	var expResp LlmResponse
	if err := json.Unmarshal(expBytes, &expResp); err != nil {
		t.Fatalf("%s: parse expected response: %v", id, err)
	}
	if !canonicalEqual(resp, expResp) {
		gotJSON, _ := json.MarshalIndent(resp, "", "  ")
		expJSON, _ := json.MarshalIndent(expResp, "", "  ")
		return fmt.Errorf("mismatch\ngot: %s\nexp: %s", gotJSON, expJSON)
	}
	return nil
}

// aggregateTCKChunks pushes a case's chunks into a new StreamAggregator and finalizes it, stopping at the
// first error.
func aggregateTCKChunks(t *testing.T, id string, rawChunks []any) (*LlmResponse, error) {
	agg := NewStreamAggregator()
	for _, rc := range rawChunks {
		b, _ := marshalJSONNoEscape(rc)
		chunk, err := UnmarshalStreamingChunk(b)
		if err != nil {
			t.Fatalf("%s: unmarshal chunk: %v", id, err)
		}
		if err := agg.Push(chunk); err != nil {
			return nil, err
		}
	}
	return agg.Finalize()
}

func runSchemaVectors(t *testing.T, root string, passed, failed *[]string) {
	doc := loadJSONFile(t, filepath.Join(root, "tck", "vectors", "schema-dialect.json"))
	cases, _ := jsonSlice(doc, "cases")
	for _, rawCase := range cases {
		c := rawCase.(map[string]any)
		id, _ := jsonString(c, "id")
		recordTCKCase(t, id, checkSchemaVectorCase(t, id, c), passed, failed)
	}
}

// checkSchemaVectorCase runs one schema-dialect case of the operation it names.
func checkSchemaVectorCase(t *testing.T, id string, c map[string]any) error {
	exp, _ := jsonMap(c, "expected")
	op, _ := jsonString(c, "operation")
	switch op {
	case "validate_dialect":
		return checkValidateDialectCase(c, exp)
	case "is_strict_conformant":
		wantStrict, _ := jsonBool(exp, "strict")
		if got := IsStrictConformant(c["schema"]); got != wantStrict {
			return fmt.Errorf("strict: got %v, exp %v", got, wantStrict)
		}
		return nil
	case "coerce_roundtrip":
		return checkCoerceRoundtripCase(t, id, c, exp)
	}
	t.Fatalf("unknown schema op %q", op)
	return nil
}

// checkValidateDialectCase compares ValidateDialect with the case: no violation, or one at the path the
// case states.
func checkValidateDialectCase(c, exp map[string]any) error {
	v := ValidateDialect(c["schema"])
	if wantOK, _ := jsonBool(exp, "ok"); wantOK {
		if v != nil {
			return fmt.Errorf("expected no violation, got %+v", v)
		}
		return nil
	}
	if v == nil {
		return fmt.Errorf("expected a violation, got none")
	}
	if wantPath, hasPath := jsonString(exp, "path"); hasPath && v.Path != wantPath {
		return fmt.Errorf("violation path: got %q, exp %q", v.Path, wantPath)
	}
	return nil
}

// checkCoerceRoundtripCase coerces through tool use: the tool definition and choice name the case's
// tool, and the response's tool input comes back as expected.extracted or fails as expected.error.
func checkCoerceRoundtripCase(t *testing.T, id string, c, exp map[string]any) error {
	toolName, _ := jsonString(c, "tool_name")
	def, choice := CoerceViaToolUse(toolName, "coerce", c["schema"])
	respBytes, _ := marshalJSONNoEscape(c["response"])
	var resp LlmResponse
	if err := json.Unmarshal(respBytes, &resp); err != nil {
		t.Fatalf("%s: unmarshal response: %v", id, err)
	}
	extracted, err := ExtractCoercedResponse(&resp, toolName)
	if tcTool, isTool := choice.(ToolChoiceTool); def.Name != toolName || !isTool || tcTool.Name != toolName {
		return fmt.Errorf("tool %q, choice %+v, exp both to name %q", def.Name, choice, toolName)
	}
	var coercion *CoercionError
	if !errors.As(err, &coercion) {
		if err != nil || !canonicalEqual(extracted, exp["extracted"]) {
			return fmt.Errorf("extracted %v (error %v), exp %v", extracted, err, exp["extracted"])
		}
		return nil
	}
	want, _ := jsonMap(exp, "error")
	got := map[string]any{"kind": coercion.KindStr()}
	if coercion.Kind == CoercionErrToolNameMismatch {
		got["expected"], got["found"] = coercion.Expected, coercion.Found
	}
	if want == nil || !canonicalEqual(got, want) {
		return fmt.Errorf("coercion error %v, exp %v", got, want)
	}
	return nil
}

func runSafeHeaderVectors(t *testing.T, root string, passed, failed *[]string) {
	doc := loadJSONFile(t, filepath.Join(root, "tck", "vectors", "safe-headers.json"))
	cases, _ := jsonSlice(doc, "cases")
	for _, rawCase := range cases {
		c := rawCase.(map[string]any)
		id, _ := jsonString(c, "id")
		headers := http.Header{}
		pairs, _ := jsonSlice(c, "headers")
		for _, rawPair := range pairs {
			pair := rawPair.([]any)
			headers.Add(pair[0].(string), pair[1].(string))
		}
		expected := map[string]string{}
		for name, value := range c["expected"].(map[string]any) {
			expected[name] = value.(string)
		}
		if reflect.DeepEqual(CaptureSafeHeaders(headers), expected) {
			*passed = append(*passed, id)
		} else {
			*failed = append(*failed, id)
		}
	}
}

func runCassetteVectors(t *testing.T, root string, passed, failed *[]string) {
	doc := loadJSONFile(t, filepath.Join(root, "tck", "vectors", "cassette-digest.json"))
	cases, _ := jsonSlice(doc, "cases")
	for _, rawCase := range cases {
		c := rawCase.(map[string]any)
		if _, isReplay := c["cassette"]; isReplay {
			continue
		}
		id, _ := jsonString(c, "id")
		recordTCKCase(t, id, checkCassetteDigestCase(t, id, c), passed, failed)
	}
}

// checkCassetteDigestCase runs one cassette digest case: the request's canonical JSON and its SHA-256,
// then, when the case names secrets, the forms of the request that must not hold them.
func checkCassetteDigestCase(t *testing.T, id string, c map[string]any) error {
	reqBytes, _ := marshalJSONNoEscape(c["request"])
	var req LlmRequest
	if err := json.Unmarshal(reqBytes, &req); err != nil {
		t.Fatalf("%s: unmarshal LlmRequest: %v", id, err)
	}
	stopMCPTimers, err := setMCPAuthorization(req, c["mcp_authorization"])
	if err != nil {
		t.Fatalf("%s: %v", id, err)
	}
	stopMCPTimers()
	defer closeMCPAuthorization(req)
	marshaled, err := json.Marshal(req)
	if err != nil {
		t.Fatalf("%s: marshal LlmRequest: %v", id, err)
	}
	val, err := decodeJSONMap(marshaled)
	if err != nil {
		t.Fatalf("%s: decode marshaled request: %v", id, err)
	}
	canon, err := JcsCanonicalize(val)
	if err != nil {
		t.Fatalf("%s: JcsCanonicalize: %v", id, err)
	}
	sha, err := RequestDigest(req)
	if err != nil {
		t.Fatalf("%s: RequestDigest: %v", id, err)
	}
	expCanon, _ := jsonString(c, "expected_canonical_json")
	expSha, _ := jsonString(c, "expected_sha256_hex")
	if canon != expCanon || sha != expSha {
		return fmt.Errorf("\ncanon got: %s\ncanon exp: %s\nsha got: %s\nsha exp: %s", canon, expCanon, sha, expSha)
	}
	secrets, has := jsonSlice(c, "must_not_contain")
	if !has {
		return nil
	}
	return checkCassetteRequestFormsRedacted(req, marshaled, canon, secrets)
}

// checkCassetteRequestFormsRedacted checks that an MCP server's token is never in the JSON form, so
// neither in the digest, and that formatting the request shows it redacted (spec §1.6). A failure names
// the form and the secret's place in must_not_contain, never its text.
func checkCassetteRequestFormsRedacted(req LlmRequest, marshaled []byte, canon string, secrets []any) error {
	forms := []struct{ name, text string }{
		{"JSON", string(marshaled)},
		{"canonical JSON", canon},
		{"%v", fmt.Sprintf("%v", req)},
		{"%+v", fmt.Sprintf("%+v", req)},
	}
	var leaks []error
	for i, secret := range secrets {
		for _, form := range forms {
			if strings.Contains(form.text, secret.(string)) {
				leaks = append(leaks, fmt.Errorf("the %s form holds must_not_contain[%d]", form.name, i))
			}
		}
	}
	for _, form := range forms[2:] {
		if !strings.Contains(form.text, "<redacted:oauth_bearer>") {
			leaks = append(leaks, fmt.Errorf("%s shows no <redacted:oauth_bearer>", form.name))
		}
	}
	return errors.Join(leaks...)
}

func runRequestDecodingVectors(t *testing.T, root string, passed, failed *[]string) {
	doc := loadJSONFile(t, filepath.Join(root, "tck", "vectors", "request-decoding.json"))
	cases, _ := jsonSlice(doc, "cases")
	for _, rawCase := range cases {
		c := rawCase.(map[string]any)
		id, _ := jsonString(c, "id")
		reqBytes, _ := marshalJSONNoEscape(c["request"])
		var req any
		switch requestType, has := jsonString(c, "type"); {
		case !has:
			req = new(LlmRequest)
		case requestType == "embedding_request":
			req = new(EmbeddingRequest)
		case requestType == "transcription_request":
			req = new(TranscriptionRequest)
		case requestType == "image_request":
			req = new(ImageRequest)
		case requestType == "speech_request":
			req = new(SpeechRequest)
		case requestType == "decision_request":
			req = new(DecisionRequest)
		default:
			t.Fatalf("%s: unknown type %q", id, requestType)
		}
		err := json.Unmarshal(reqBytes, req)
		exp, _ := jsonMap(c, "expected")
		wantOK, _ := jsonBool(exp, "ok")
		if (err == nil) == wantOK && (err == nil || isConfiguration(err)) {
			*passed = append(*passed, id)
		} else {
			t.Logf("FAIL %s: unmarshal error %v", id, err)
			*failed = append(*failed, id)
		}
	}
}

// jsonForm reads the JSON form of one type into a value, which json.Marshal writes.
type jsonForm func(data []byte) (any, error)

func formOf[T any](data []byte) (any, error) {
	var value T
	err := json.Unmarshal(data, &value)
	return value, err
}

// jsonForms holds the types of json-forms.json that are read; an llm_provider_error is only written.
var jsonForms = map[string]jsonForm{
	"llm_request":            formOf[LlmRequest],
	"embedding_request":      formOf[EmbeddingRequest],
	"transcription_request":  formOf[TranscriptionRequest],
	"image_request":          formOf[ImageRequest],
	"speech_request":         formOf[SpeechRequest],
	"decision_request":       formOf[DecisionRequest],
	"llm_response":           formOf[LlmResponse],
	"embedding_response":     formOf[EmbeddingResponse],
	"transcription_response": formOf[TranscriptionResponse],
	"image_response":         formOf[ImageResponse],
	"speech_response":        formOf[SpeechResponse],
	"decision_response":      formOf[DecisionResponse],
	"streaming_chunk":        func(data []byte) (any, error) { return UnmarshalStreamingChunk(data) },
	"speech_chunk":           func(data []byte) (any, error) { return UnmarshalSpeechChunk(data) },
	"model_spec":             formOf[ModelSpec],
	"model_info":             formOf[ModelInfo],
}

// runJSONFormVectors runs json-forms.json (spec §1.5): each value is read, written, and read again to an equal one.
func runJSONFormVectors(t *testing.T, root string, passed, failed *[]string) {
	doc := loadJSONFile(t, filepath.Join(root, "tck", "vectors", "json-forms.json"))
	cases, _ := jsonSlice(doc, "cases")
	for _, rawCase := range cases {
		c := rawCase.(map[string]any)
		id, _ := jsonString(c, "id")
		recordTCKCase(t, id, runJSONFormCase(c), passed, failed)
	}
}

func runJSONFormCase(c map[string]any) error {
	typeName, _ := jsonString(c, "type")
	if typeName == "llm_provider_error" {
		form, _ := jsonMap(c, "json")
		providerErr, err := providerErrorOf(form)
		if err != nil {
			return err
		}
		return sameJSON(providerErr, form)
	}
	read, known := jsonForms[typeName]
	if !known {
		return fmt.Errorf("unknown type %q", typeName)
	}
	data, err := marshalJSONNoEscape(c["json"])
	if err != nil {
		return err
	}
	value, err := read(data)
	exp, _ := jsonMap(c, "expected")
	if wantOK, _ := jsonBool(exp, "ok"); !wantOK {
		if !isConfiguration(err) {
			return fmt.Errorf("read %+v, %v, expected a configuration error", value, err)
		}
		return nil
	}
	if err != nil {
		return err
	}
	written, has := c["written"]
	if !has {
		written = c["json"]
	}
	if err := sameJSON(value, written); err != nil {
		return err
	}
	data, err = json.Marshal(value)
	if err != nil {
		return err
	}
	again, err := read(data)
	if err != nil {
		return fmt.Errorf("read what was written: %w", err)
	}
	if !reflect.DeepEqual(value, again) {
		return fmt.Errorf("read %+v, and again %+v", value, again)
	}
	return nil
}

// providerErrorOf makes the error that form is the JSON form of.
func providerErrorOf(form map[string]any) (*LlmProviderError, error) {
	message, _ := jsonString(form, "message")
	detail, _ := jsonString(form, "detail")
	status, _ := jsonUint64(form, "status")
	reason, _ := jsonString(form, "reason")
	switch kind, _ := jsonString(form, "kind"); LlmProviderErrorKind(kind) {
	case ErrKindCancelled:
		return NewCancelledError(), nil
	case ErrKindConfiguration:
		return NewConfigurationError(message), nil
	case ErrKindCapabilityUnsupported:
		capability, _ := jsonString(form, "capability")
		return NewCapabilityUnsupportedError(ChatCapability(capability)), nil
	case ErrKindContextExceeded:
		model, _ := jsonString(form, "model")
		return NewContextExceededError(model), nil
	case ErrKindFiltered:
		encoded, err := marshalJSONNoEscape(form["reason"])
		if err != nil {
			return nil, err
		}
		category, err := UnmarshalSafetyCategory(encoded)
		return NewFilteredError(category), err
	case ErrKindRateLimited:
		var after *uint64
		if seconds, has := jsonUint64(form, "retry_after_seconds"); has {
			after = &seconds
		}
		limited := NewRateLimitedErrorWithReason(RateLimitReason(reason), after)
		limited.Message = message
		return limited, nil
	case ErrKindTransient:
		return NewTransientError(uint16(status), detail), nil
	case ErrKindUpstreamTimeout:
		phase, _ := jsonString(form, "phase")
		return NewUpstreamTimeoutError(UpstreamTimeoutPhase(phase)), nil
	case ErrKindStatus:
		return NewStatusError(uint16(status), message), nil
	case ErrKindParse:
		return NewParseError(detail), nil
	case ErrKindHTTP:
		return NewHTTPError(detail), nil
	case ErrKindInternal:
		return NewInternalError(detail), nil
	default:
		return nil, fmt.Errorf("unknown error kind %q", kind)
	}
}

// runDecisionVectors runs decisions.json (spec §7.6, §8.1): the rules of a decision request and the reading of
// an answer.
func runDecisionVectors(t *testing.T, root string, passed, failed *[]string) {
	doc := loadJSONFile(t, filepath.Join(root, "tck", "vectors", "decisions.json"))
	cases, _ := jsonSlice(doc, "cases")
	for _, rawCase := range cases {
		c := rawCase.(map[string]any)
		id, _ := jsonString(c, "id")
		recordTCKCase(t, id, runDecisionCase(c), passed, failed)
	}
}

func runDecisionCase(c map[string]any) error {
	var req DecisionRequest
	if err := decodeTCKValue(c["request"], &req); err != nil {
		return fmt.Errorf("parse request: %w", err)
	}
	exp, _ := jsonMap(c, "expected")
	wantOK, _ := jsonBool(exp, "ok")
	expErr, _ := jsonMap(exp, "error")
	operation, _ := jsonString(c, "operation")
	switch operation {
	case "check_decision_request":
		var capabilities DecisionCapabilities
		if err := decodeTCKValue(c["capabilities"], &capabilities); err != nil {
			return fmt.Errorf("parse capabilities: %w", err)
		}
		err := CheckDecisionRequest(req, capabilities)
		if wantOK {
			return err
		}
		if err == nil {
			return errors.New("accepted, expected a refusal")
		}
		return verifyExpectedProviderError(err, expErr)
	case "parse_decision":
		kind, _ := jsonString(c, "provider_kind")
		body := []byte(fmt.Sprint(c["body_text"]))
		if _, isText := c["body_text"]; !isText {
			encoded, err := marshalJSONNoEscape(c["body_json"])
			if err != nil {
				return err
			}
			body = encoded
		}
		resp, err := ParseDecision(ProviderKind(kind), req, body)
		if !wantOK {
			if err == nil {
				return fmt.Errorf("read %+v, expected a refusal", resp)
			}
			return verifyExpectedProviderError(err, expErr)
		}
		if err != nil {
			return err
		}
		return sameJSON(resp, exp["response"])
	}
	return fmt.Errorf("unknown operation %q", operation)
}

// decodeTCKValue decodes a value of a vector into out, as its JSON form.
func decodeTCKValue(value any, out any) error {
	encoded, err := marshalJSONNoEscape(value)
	if err != nil {
		return err
	}
	return json.Unmarshal(encoded, out)
}

// isConfiguration reports whether err is a configuration error.
func isConfiguration(err error) bool {
	var refused *LlmProviderError
	return errors.As(err, &refused) && refused.Kind == ErrKindConfiguration
}

// runCassetteReplayVectors runs the cassette replay cases (spec §6.4): the cassette is loaded through
// its strict JSON form, then each step runs against a ReplayProvider.
func runCassetteReplayVectors(t *testing.T, root string, passed, failed *[]string) {
	doc := loadJSONFile(t, filepath.Join(root, "tck", "vectors", "cassette-digest.json"))
	cases, _ := jsonSlice(doc, "cases")
	for _, rawCase := range cases {
		c := rawCase.(map[string]any)
		if _, isReplay := c["cassette"]; !isReplay {
			continue
		}
		id, _ := jsonString(c, "id")
		recordTCKCase(t, id, runCassetteReplayCase(c), passed, failed)
	}
}

func runCassetteReplayCase(c map[string]any) error {
	raw, err := marshalJSONNoEscape(c["cassette"])
	if err != nil {
		return err
	}
	var cassette LlmCassette
	loadErr := json.Unmarshal(raw, &cassette)
	if refused, _ := c["expected_refused"].(bool); refused {
		if loadErr == nil {
			return fmt.Errorf("cassette loaded, expected a refusal")
		}
		if !isConfiguration(loadErr) {
			return fmt.Errorf("refused as %v, expected configuration", loadErr)
		}
		return nil
	}
	if loadErr != nil {
		return fmt.Errorf("cassette refused: %w", loadErr)
	}
	kind, _ := jsonString(c, "provider_kind")
	replayer := NewReplayProvider(ProviderKind(kind), cassette)
	steps, _ := jsonSlice(c, "steps")
	for i, rawStep := range steps {
		if err := runCassetteReplayStep(replayer, rawStep.(map[string]any)); err != nil {
			return fmt.Errorf("step %d: %w", i, err)
		}
	}
	return nil
}

// runCassetteReplayStep runs one step of a replay case: close the replayer, ask it for an embedder, or
// make a call and compare its outcome.
func runCassetteReplayStep(replayer *ReplayProvider, step map[string]any) error {
	op, _ := jsonString(step, "op")
	switch op {
	case "close":
		if err := replayer.Close(); err != nil {
			return fmt.Errorf("close: %w", err)
		}
		return nil
	case "embedder":
		var provider Provider = replayer
		if _, has := provider.Embedder(); has == step["expected_absent"].(bool) {
			return fmt.Errorf("embedder there: %v, expected %v", has, step)
		}
		return nil
	case "decider":
		var provider Provider = replayer
		if _, has := provider.Decider(); has == step["expected_absent"].(bool) {
			return fmt.Errorf("decider there: %v, expected %v", has, step)
		}
		return nil
	}
	var req LlmRequest
	if reqVal, hasReq := step["request"]; hasReq {
		reqBytes, _ := marshalJSONNoEscape(reqVal)
		if err := json.Unmarshal(reqBytes, &req); err != nil {
			return fmt.Errorf("unmarshal LlmRequest: %w", err)
		}
	}
	cancelled, _ := step["cancelled"].(bool)
	resp, callErr := callCassetteReplayStep(replayer, op, req, cancelled)
	return checkCassetteReplayStepOutcome(step, resp, callErr)
}

// callCassetteReplayStep makes a step's call (dispatch, dispatch_stream or list_models) on a context of its
// own, cancelled before the call when the step is cancelled. Only dispatch has a response.
func callCassetteReplayStep(replayer *ReplayProvider, op string, req LlmRequest, cancelled bool) (*LlmResponse, error) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if cancelled {
		cancel()
	}
	chat, ok := replayer.Chat()
	if !ok {
		return nil, errors.New("a replay provider has a chat")
	}
	switch op {
	case "dispatch":
		return chat.Dispatch(ctx, req)
	case "dispatch_stream":
		stream, err := chat.DispatchStream(ctx, req)
		if stream != nil {
			_ = stream.Close()
		}
		return nil, err
	case "list_models":
		_, err := replayer.ListModels(ctx)
		return nil, err
	}
	return nil, fmt.Errorf("unknown op %q", op)
}

// checkCassetteReplayStepOutcome compares a step's call with expected_error or expected_response.
func checkCassetteReplayStepOutcome(step map[string]any, resp *LlmResponse, callErr error) error {
	expResp, wantsResp := step["expected_response"]
	expErr, wantsErr := jsonMap(step, "expected_error")
	switch {
	case callErr != nil && wantsErr:
		return verifyExpectedProviderError(callErr, expErr)
	case callErr != nil:
		return fmt.Errorf("failed with %v, expected %v", callErr, step)
	case !wantsResp || resp == nil:
		return fmt.Errorf("succeeded, expected %v", step)
	}
	if err := sameJSON(resp, expResp); err != nil {
		return fmt.Errorf("response: %w", err)
	}
	return nil
}

// sameJSON compares the JSON form of got with a case's expected value.
func sameJSON(got, want any) error {
	gotBytes, err := json.Marshal(got)
	if err != nil {
		return err
	}
	wantBytes, err := marshalJSONNoEscape(want)
	if err != nil {
		return err
	}
	gotVal, err := decodeAnyPreserveNumbers(gotBytes)
	if err != nil {
		return err
	}
	wantVal, err := decodeAnyPreserveNumbers(wantBytes)
	if err != nil {
		return err
	}
	if !reflect.DeepEqual(exactNumbers(gotVal), exactNumbers(wantVal)) {
		return fmt.Errorf("got: %s\nexp: %s", gotBytes, wantBytes)
	}
	return nil
}

// exactNumber is the value of a JSON number, written one way: 1 and 1.0 are the same, and no digit is lost.
type exactNumber string

// exactNumbers replaces every number of a decoded JSON value by its exactNumber.
func exactNumbers(value any) any {
	switch v := value.(type) {
	case json.Number:
		exact, ok := new(big.Rat).SetString(v.String())
		if !ok {
			return v
		}
		return exactNumber(exact.RatString())
	case []any:
		out := make([]any, len(v))
		for i, item := range v {
			out[i] = exactNumbers(item)
		}
		return out
	case map[string]any:
		out := make(map[string]any, len(v))
		for key, item := range v {
			out[key] = exactNumbers(item)
		}
		return out
	default:
		return v
	}
}

// verifySession asks tck/server whether the requests of the session were the expected ones.
func verifySession(client *http.Client, serverURL, sid string) error {
	resp, err := client.Post(serverURL+"/__tck/session/"+sid+"/verify", "application/json", nil)
	if err != nil {
		return fmt.Errorf("verify HTTP error: %w", err)
	}
	defer resp.Body.Close()
	var verify map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&verify); err != nil {
		return fmt.Errorf("verify JSON error: %w", err)
	}
	if okVal, _ := verify["ok"].(bool); !okVal {
		return fmt.Errorf("tck/server wire verification failed: %v", verify)
	}
	return nil
}

func runResponseHelperVectors(t *testing.T, root string, passed, failed *[]string) {
	doc := loadJSONFile(t, filepath.Join(root, "tck", "vectors", "response-helpers.json"))
	cases, _ := jsonSlice(doc, "cases")
	for _, rawCase := range cases {
		c := rawCase.(map[string]any)
		id, _ := jsonString(c, "id")
		recordTCKCase(t, id, checkResponseHelperCase(t, id, c), passed, failed)
	}
}

// checkResponseHelperCase runs one response-helpers case: every LlmResponse projection the case states
// an expected value for is compared, and each mismatch is reported.
func checkResponseHelperCase(t *testing.T, id string, c map[string]any) error {
	respBytes, _ := marshalJSONNoEscape(c["response"])
	var resp LlmResponse
	if err := json.Unmarshal(respBytes, &resp); err != nil {
		t.Fatalf("%s: unmarshal LlmResponse: %v", id, err)
	}
	exp, _ := jsonMap(c, "expected")
	var mismatches []error
	for _, check := range []func(*LlmResponse, map[string]any) error{
		checkResponseHelperText,
		checkResponseHelperContainerID,
		checkResponseHelperThinking,
		checkResponseHelperToolUses,
		checkResponseHelperAssistantMessage,
		checkResponseHelperParseJSON,
	} {
		mismatches = append(mismatches, check(&resp, exp))
	}
	return errors.Join(mismatches...)
}

// checkResponseHelperText compares Text() with expected.text.
func checkResponseHelperText(resp *LlmResponse, exp map[string]any) error {
	if expText, has := jsonString(exp, "text"); has && resp.Text() != expText {
		return fmt.Errorf("text mismatch: got %q, exp %q", resp.Text(), expText)
	}
	return nil
}

// checkResponseHelperContainerID compares ContainerID() with expected.container_id (null: none).
func checkResponseHelperContainerID(resp *LlmResponse, exp map[string]any) error {
	want, has := exp["container_id"]
	if !has {
		return nil
	}
	var got any
	if containerID := resp.ContainerID(); containerID != nil {
		got = *containerID
	}
	if got != want {
		return fmt.Errorf("container id mismatch: got %v, exp %v", got, want)
	}
	return nil
}

// checkResponseHelperThinking compares Thinking() with expected.thinking.
func checkResponseHelperThinking(resp *LlmResponse, exp map[string]any) error {
	if expThinking, has := jsonString(exp, "thinking"); has && resp.Thinking() != expThinking {
		return fmt.Errorf("thinking mismatch: got %q, exp %q", resp.Thinking(), expThinking)
	}
	return nil
}

// checkResponseHelperToolUses compares the JSON form of ToolUses() with expected.tool_uses.
func checkResponseHelperToolUses(resp *LlmResponse, exp map[string]any) error {
	expTools := exp["tool_uses"]
	if expTools == nil {
		return nil
	}
	actualBytes, err := json.Marshal(resp.ToolUses())
	if err != nil {
		return fmt.Errorf("marshal ToolUses: %w", err)
	}
	var actualAny any
	dec := json.NewDecoder(bytes.NewReader(actualBytes))
	dec.UseNumber()
	if err := dec.Decode(&actualAny); err != nil {
		return fmt.Errorf("decode ToolUses: %w", err)
	}
	if !canonicalEqual(actualAny, expTools) {
		return fmt.Errorf("tool_uses mismatch\ngot: %s\nexp: %v", string(actualBytes), expTools)
	}
	return nil
}

// checkResponseHelperAssistantMessage compares ToAssistantMessage() with expected.assistant_message.
func checkResponseHelperAssistantMessage(resp *LlmResponse, exp map[string]any) error {
	expMsgVal := exp["assistant_message"]
	if expMsgVal == nil {
		return nil
	}
	expMsgBytes, _ := marshalJSONNoEscape(expMsgVal)
	var expMsg Message
	if err := json.Unmarshal(expMsgBytes, &expMsg); err != nil {
		return fmt.Errorf("unmarshal expected assistant_message: %w", err)
	}
	if gotMsg := resp.ToAssistantMessage(); !canonicalEqual(gotMsg, expMsg) {
		return fmt.Errorf("assistant_message mismatch\ngot: %+v\nexp: %+v", gotMsg, expMsg)
	}
	return nil
}

// checkResponseHelperParseJSON compares DecodeJSON with expected.parse_json: the value it decodes, or the
// kind of error it fails with.
func checkResponseHelperParseJSON(resp *LlmResponse, exp map[string]any) error {
	pj, has := jsonMap(exp, "parse_json")
	if !has {
		return nil
	}
	outcome, _ := jsonString(pj, "outcome")
	var decoded any
	err := resp.DecodeJSON(&decoded)
	switch outcome {
	case "ok":
		if err != nil || !canonicalEqual(decoded, pj["value"]) {
			return fmt.Errorf("DecodeJSON mismatch: err=%v got=%v exp=%v", err, decoded, pj["value"])
		}
		return nil
	case "error":
		wantKind, _ := jsonString(pj, "error_kind")
		var pe *LlmProviderError
		if !errors.As(err, &pe) || pe.KindStr() != wantKind {
			return fmt.Errorf("DecodeJSON expected error %q, got %v", wantKind, err)
		}
		return nil
	}
	return fmt.Errorf("unknown parse_json outcome %q", outcome)
}

func runMessageHelperVectors(t *testing.T, root string, passed, failed *[]string) {
	doc := loadJSONFile(t, filepath.Join(root, "tck", "vectors", "message-helpers.json"))
	cases, _ := jsonSlice(doc, "cases")
	for _, rawCase := range cases {
		c := rawCase.(map[string]any)
		id, _ := jsonString(c, "id")
		recordTCKCase(t, id, checkMessageHelperCase(t, id, c), passed, failed)
	}
}

// checkMessageHelperCase runs one message-helpers case: the Message constructor it names, then the
// message or error against the expected outcome.
func checkMessageHelperCase(t *testing.T, id string, c map[string]any) error {
	gotMsg, gotErr := runMessageHelper(t, id, c)
	exp, _ := jsonMap(c, "expected")
	outcome, _ := jsonString(exp, "outcome")
	ok := false
	switch outcome {
	case "ok":
		ok = gotErr == nil && canonicalEqual(gotMsg, expectedHelperMessage(t, id, exp))
	case "error":
		ok = gotErr != nil && messageHelperErrorMatches(gotErr, exp)
	}
	if !ok {
		return fmt.Errorf("msg=%+v err=%v", gotMsg, gotErr)
	}
	return nil
}

// runMessageHelper calls the Message constructor a message-helpers case names with the case's arguments.
func runMessageHelper(t *testing.T, id string, c map[string]any) (Message, error) {
	op, _ := jsonString(c, "op")
	tid, _ := jsonString(c, "tool_use_id")
	out, _ := jsonString(c, "output")
	switch op {
	case "tool_result":
		return ToolResultMessage(tid, out), nil
	case "tool_error":
		return ToolErrorMessage(tid, out), nil
	case "tool_results":
		return ToolResultsMessage(messageHelperToolResultBlocks(t, id, c)...)
	}
	t.Fatalf("unknown message-helper op %q", op)
	return Message{}, nil
}

// messageHelperToolResultBlocks are a tool_results case's blocks, each of which must be a tool result.
func messageHelperToolResultBlocks(t *testing.T, id string, c map[string]any) []ToolResultBlock {
	rawBlocks, _ := jsonSlice(c, "blocks")
	blocks := make([]ToolResultBlock, 0, len(rawBlocks))
	for _, rb := range rawBlocks {
		bBytes, _ := marshalJSONNoEscape(rb)
		cb, err := UnmarshalContentBlock(bBytes)
		if err != nil {
			t.Fatalf("%s: unmarshal content block: %v", id, err)
		}
		trb, ok := cb.(ToolResultBlock)
		if !ok {
			t.Fatalf("%s: expected ToolResultBlock, got %T", id, cb)
		}
		blocks = append(blocks, trb)
	}
	return blocks
}

// expectedHelperMessage is a message-helpers case's expected.message.
func expectedHelperMessage(t *testing.T, id string, exp map[string]any) Message {
	expMsgBytes, _ := marshalJSONNoEscape(exp["message"])
	var expMsg Message
	if err := json.Unmarshal(expMsgBytes, &expMsg); err != nil {
		t.Fatalf("%s: unmarshal expected message: %v", id, err)
	}
	return expMsg
}

// messageHelperErrorMatches reports whether a constructor's error has the kind of expected.error, when the
// case states one.
func messageHelperErrorMatches(err error, exp map[string]any) bool {
	expErrObj, hasErr := jsonMap(exp, "error")
	if !hasErr {
		return true
	}
	expKind, _ := jsonString(expErrObj, "kind")
	var pe *LlmProviderError
	return errors.As(err, &pe) && string(pe.Kind) == expKind
}

// wireRequestTexts gives the request of each scenario as its JSON text: a map would lose the order of the
// keys of its schemas, which key_order compares.
func wireRequestTexts(t *testing.T, path string) []json.RawMessage {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	var doc struct {
		Scenarios []struct {
			Request json.RawMessage `json:"request"`
		} `json:"scenarios"`
	}
	if err := json.Unmarshal(data, &doc); err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
	texts := make([]json.RawMessage, len(doc.Scenarios))
	for i, sc := range doc.Scenarios {
		texts[i] = sc.Request
	}
	return texts
}

// waitingScenariosAtOnce is how many of the scenarios that state a wait run side by side.
const waitingScenariosAtOnce = 8

// statedWait is a wait a scenario states: a delay of the server, a cancellation, a close, a limit that passes.
var statedWait = regexp.MustCompile(`_ms":[1-9]`)

func runWireSuites(t *testing.T, root, serverURL string, passed, failed *[]string) {
	entries, err := os.ReadDir(filepath.Join(root, "tck", "wire"))
	if err != nil {
		t.Fatalf("read tck/wire: %v", err)
	}
	var files []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".json") {
			files = append(files, filepath.Join(root, "tck", "wire", e.Name()))
		}
	}
	slices.Sort(files)

	httpClient := &http.Client{Timeout: 30 * time.Second}
	var all []map[string]any
	for _, wf := range files {
		doc := loadJSONFile(t, wf)
		scenarios, _ := jsonSlice(doc, "scenarios")
		requests := wireRequestTexts(t, wf)
		for i, rawSC := range scenarios {
			sc := rawSC.(map[string]any)
			if requests[i] != nil {
				sc["request"] = requests[i]
			}
			all = append(all, sc)
		}
	}
	errs := make([]error, len(all))
	var waiting []int
	for i, sc := range all {
		text, err := json.Marshal(sc)
		if err != nil {
			t.Fatalf("scenario %v: %v", sc["id"], err)
		}
		if statedWait.Match(text) {
			waiting = append(waiting, i)
			continue
		}
		errs[i] = executeWireScenario(httpClient, serverURL, sc)
	}
	// The ones that wait run last, beside each other alone: a large body next to them would hold up their timers.
	places := make(chan struct{}, waitingScenariosAtOnce)
	var running sync.WaitGroup
	for _, i := range waiting {
		places <- struct{}{}
		running.Go(func() {
			defer func() { <-places }()
			errs[i] = executeWireScenario(httpClient, serverURL, all[i])
		})
	}
	running.Wait()
	for i, sc := range all {
		id, _ := jsonString(sc, "id")
		recordTCKCase(t, id, errs[i], passed, failed)
	}
}

// wireScenarioRun is a wire scenario under way (spec §8.2): the scenario, its expectations, and what the
// checks after the call need.
type wireScenarioRun struct {
	sc       map[string]any
	exp      map[string]any
	outcome  string
	recorder *recordingObserver
	parts    retryParts
	// traceContexts is set when the scenario answers the trace_context callback.
	traceContexts *scriptedTraceContext
	secret        string
	// verifyExchanges asks tck/server whether the session's HTTP exchanges were the expected ones.
	verifyExchanges func() error
}

func executeWireScenario(httpClient *http.Client, serverURL string, sc map[string]any) error {
	id, _ := jsonString(sc, "id")
	sid, baseURL, err := beginWireSession(httpClient, serverURL, id)
	if err != nil {
		return err
	}
	profV, _ := jsonMap(sc, "profile")
	profile, err := wireScenarioProfile(profV, baseURL)
	if err != nil {
		return err
	}
	cred, err := wireScenarioCredential(sc)
	if err != nil {
		return err
	}
	if cred != nil {
		defer cred.Close()
	}

	credMap, _ := jsonMap(sc, "credential")
	secret, _ := jsonString(credMap, "key")
	for _, field := range []string{"token", "access_token"} {
		if v, ok := jsonString(credMap, field); ok {
			secret = v
		}
	}
	run := &wireScenarioRun{
		sc:              sc,
		exp:             exp0(sc),
		recorder:        &recordingObserver{},
		secret:          secret,
		verifyExchanges: func() error { return verifySession(httpClient, serverURL, sid) },
	}
	run.outcome, _ = jsonString(run.exp, "outcome")
	opts, err := run.clientOptions(profV)
	if err != nil {
		return err
	}
	provider, err := CreateProvider(profile, cred, opts)
	// The provider has read it.
	_ = opts.ClientIdentity.Close()
	if err != nil {
		return fmt.Errorf("CreateProvider failed: %w", err)
	}
	if closer, ok := provider.(interface{ Close() error }); ok {
		defer closer.Close()
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	co, _ := jsonMap(sc, "client_options")
	// cancel_after_ms: the call is cancelled that long after it starts; 0 cancels it now.
	if cancelAfterMs, ok := jsonUint64(co, "cancel_after_ms"); ok {
		afterTCKMillis(cancelAfterMs, cancel)
	}
	// Taken before the provider is closed: closing must end it too.
	embedder, hasEmbedder := provider.Embedder()
	transcriber, hasTranscriber := provider.Transcriber()
	generator, hasGenerator := provider.ImageGenerator()
	speaker, hasSpeaker := provider.SpeechGenerator()
	decider, hasDecider := provider.Decider()
	// close_after_ms: the provider is closed that long after the call starts; 0 closes it now.
	if closeAfterMs, ok := jsonUint64(co, "close_after_ms"); ok {
		times, stated := jsonUint64(co, "close_times")
		if !stated {
			times = 1
		}
		afterTCKMillis(closeAfterMs, func() {
			for range times {
				_ = provider.(interface{ Close() error }).Close()
			}
		})
	}
	// drop_after_ms: Go's native task cancellation is its context.
	if dropAfterMs, ok := jsonUint64(sc, "drop_after_ms"); ok {
		time.AfterFunc(time.Duration(dropAfterMs)*time.Millisecond, cancel)
	}

	mode, _ := jsonString(sc, "mode")
	switch mode {
	case "embed":
		return runWireOptionalOperation(ctx, run, "embedder", hasEmbedder, "embedding_response",
			func(ctx context.Context, req EmbeddingRequest) (any, error) { return embedder.Embed(ctx, req) })
	case "transcribe":
		return runWireOptionalOperation(ctx, run, "transcriber", hasTranscriber, "transcription_response",
			func(ctx context.Context, req TranscriptionRequest) (any, error) {
				return transcriber.Transcribe(ctx, req)
			})
	case "generate_image":
		return runWireOptionalOperation(ctx, run, "image generator", hasGenerator, "image_response",
			func(ctx context.Context, req ImageRequest) (any, error) { return generator.GenerateImage(ctx, req) })
	case "generate_speech_stream":
		return run.generateSpeechStream(ctx, speaker, hasSpeaker)
	case "generate_speech":
		return runWireOptionalOperation(ctx, run, "speech generator", hasSpeaker, "speech_response",
			func(ctx context.Context, req SpeechRequest) (any, error) { return speaker.GenerateSpeech(ctx, req) })
	case "decide":
		return runWireOptionalOperation(ctx, run, "decider", hasDecider, "decision_response",
			func(ctx context.Context, req DecisionRequest) (any, error) { return decider.Decide(ctx, req) })
	case "list_models":
		return run.listModels(ctx, provider)
	}
	return run.dispatch(ctx, provider, mode)
}

// beginWireSession opens a tck/server session for the scenario: its id and the base URL to call.
func beginWireSession(httpClient *http.Client, serverURL, scenarioID string) (sid, baseURL string, err error) {
	beginBody, _ := json.Marshal(map[string]string{"scenario_id": scenarioID})
	resp, err := httpClient.Post(serverURL+"/__tck/session", "application/json", bytes.NewReader(beginBody))
	if err != nil {
		return "", "", fmt.Errorf("begin session HTTP error: %w", err)
	}
	defer resp.Body.Close()
	var begin map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&begin); err != nil {
		return "", "", fmt.Errorf("begin session JSON error: %w", err)
	}
	sid, _ = jsonString(begin, "session_id")
	baseURL, _ = jsonString(begin, "base_url")
	if sid == "" || baseURL == "" {
		return "", "", fmt.Errorf("missing session_id/base_url in %v", begin)
	}
	return sid, baseURL, nil
}

// wireScenarioProfile is the scenario's profile, pointed at the session's base URL plus base_url_suffix.
func wireScenarioProfile(profV map[string]any, baseURL string) (*ProviderProfile, error) {
	if suffix, ok := jsonString(profV, "base_url_suffix"); ok {
		baseURL += suffix
	}
	profID, _ := jsonString(profV, "id")
	kindStr, _ := jsonString(profV, "kind")
	var reasoningField *ReasoningField
	if s, ok := jsonString(profV, "reasoning_field"); ok {
		f := ReasoningField(s)
		reasoningField = &f
	}
	profile, err := NewProviderProfile(ProviderProfileParams{
		ID:             profID,
		Kind:           ProviderKind(kindStr),
		BaseURL:        &baseURL,
		APIVersion:     optJSONString(profV, "api_version"),
		Deployment:     optJSONString(profV, "deployment"),
		ReasoningField: reasoningField,
	})
	if err != nil {
		return nil, fmt.Errorf("NewProviderProfile failed: %w", err)
	}
	return profile, nil
}

// wireScenarioCredential is the scenario's credential, nil when it states none; the caller closes it.
func wireScenarioCredential(sc map[string]any) (*ProviderCredential, error) {
	credMap, ok := jsonMap(sc, "credential")
	if !ok {
		return nil, nil
	}
	cred, err := parseTCKCredential(credMap)
	if err != nil {
		return nil, fmt.Errorf("parseTCKCredential: %w", err)
	}
	return cred, nil
}

// clientOptions are the scenario's client options: the profile's chat_capabilities_override (an empty list is a
// chat with no capabilities), what
// client_options states, and the observer the scenario asks for (a panicking one for faulty_observer, the
// recording one when expected.observer is stated).
func (r *wireScenarioRun) clientOptions(profV map[string]any) (ClientOptions, error) {
	opts := DefaultClientOptions()
	if capsRaw, ok := jsonSlice(profV, "chat_capabilities_override"); ok {
		set := NewChatCapabilitySet()
		for _, item := range capsRaw {
			if s, ok := item.(string); ok {
				set[ChatCapability(s)] = struct{}{}
			}
		}
		opts.ChatCapabilitiesOverride = set
	}
	if co, ok := jsonMap(r.sc, "client_options"); ok {
		parts, err := applyWireClientOptions(co, &opts)
		if err != nil {
			return opts, err
		}
		r.parts = parts
		if r.traceContexts, err = applyTransportOptions(co, &opts); err != nil {
			return opts, err
		}
	}
	if faulty, _ := r.sc["faulty_observer"].(bool); faulty {
		opts.Observer = panickingObserver{}
	} else if _, observed := r.exp["observer"]; observed {
		opts.Observer = r.recorder
	}
	return opts, nil
}

// applyWireClientOptions sets what a scenario's client_options states: the timeouts, the retry policy and
// limiter (spec §8.2), and the OpenRouter options.
func applyWireClientOptions(co map[string]any, opts *ClientOptions) (retryParts, error) {
	for key, timeout := range map[string]*time.Duration{
		"connect_timeout_ms":   &opts.ConnectTimeout,
		"unary_deadline_ms":    &opts.UnaryDeadline,
		"awaiting_response_ms": &opts.AwaitingResponse,
		"stream_idle_ms":       &opts.StreamIdle,
	} {
		if d, ok := durationMsField(co, key); ok {
			*timeout = d
		}
	}
	parts, err := applyRetryOptions(co, opts)
	if err != nil {
		return parts, err
	}
	applyTCKOpenRouterHeaders(co, opts)
	if v, exists := co["openrouter_provider_preferences"]; exists && v != nil {
		opts.OpenRouterProviderPreferences = v
	}
	return parts, nil
}

// afterTCKMillis runs f that many milliseconds from now, or at once for 0.
func afterTCKMillis(ms uint64, f func()) {
	if ms == 0 {
		f()
		return
	}
	time.AfterFunc(time.Duration(ms)*time.Millisecond, f)
}

// decodeWireRequest is the scenario's request as a Req; a failure to decode it is reported as what.
func decodeWireRequest[Req any](sc map[string]any, what string) (Req, error) {
	var req Req
	reqBytes, _ := marshalJSONNoEscape(sc["request"])
	if err := json.Unmarshal(reqBytes, &req); err != nil {
		return req, fmt.Errorf("%s: %w", what, err)
	}
	return req, nil
}

// checkAfterCall checks what the call left behind: the observer's events, the scripted policy's and
// recording limiter's records, the answers of the trace_context callback, and the outbound wire
// expectations tck/server verifies (headers, query, body, exchange count).
func (r *wireScenarioRun) checkAfterCall() error {
	if err := checkObserver(r.recorder, r.exp, r.secret); err != nil {
		return err
	}
	if err := r.parts.check(r.exp); err != nil {
		return err
	}
	if err := r.traceContexts.check(); err != nil {
		return err
	}
	return r.verifyExchanges()
}

// checkWireCallOutcome checks a call against expected.outcome: ok runs checkResponse on what the call
// gave, error compares the call's error with expected.error. unexpectedOK describes the result of a call
// that succeeded where an error was expected; it runs only then.
func checkWireCallOutcome(outcome string, callErr error, exp map[string]any, unexpectedOK func() string, checkResponse func() error) error {
	switch outcome {
	case "ok":
		if callErr != nil {
			return fmt.Errorf("expected ok, got error: %v", callErr)
		}
		return checkResponse()
	case "error":
		if callErr == nil {
			return fmt.Errorf("expected error, got %s", unexpectedOK())
		}
		expErr, _ := jsonMap(exp, "error")
		return verifyExpectedProviderError(callErr, expErr)
	}
	return fmt.Errorf("unknown expected outcome %q", outcome)
}

// checkOutcome checks the outcome of a call whose stream the scenario may abandon: abandoned exactly when
// the outcome says so, else ok or error as checkWireCallOutcome checks them.
func (r *wireScenarioRun) checkOutcome(abandoned bool, callErr error, unexpectedOK func() string, checkResponse func() error) error {
	if abandoned != (r.outcome == "abandoned") {
		return fmt.Errorf("expected outcome %q, abandoned: %v", r.outcome, abandoned)
	}
	if abandoned {
		return nil
	}
	return checkWireCallOutcome(r.outcome, callErr, r.exp, unexpectedOK, checkResponse)
}

// runWireOptionalOperation runs a scenario on one of the provider's optional operations (embed,
// transcribe, generate_image, generate_speech): the outcome is absent exactly when the provider has no
// operation of the kind, named name; otherwise the call with the scenario's request, its outcome against
// expected[responseKey] or expected.error, and the checks after the call.
func runWireOptionalOperation[Req any](ctx context.Context, r *wireScenarioRun, name string, present bool, responseKey string, call func(context.Context, Req) (any, error)) error {
	if present == (r.outcome == "absent") {
		return fmt.Errorf("%s there: %v, expected outcome %q", name, present, r.outcome)
	}
	if !present {
		return r.checkAfterCall()
	}
	req, err := decodeWireRequest[Req](r.sc, "unmarshal "+reflect.TypeFor[Req]().Name())
	if err != nil {
		return err
	}
	resp, callErr := call(ctx, req)
	err = checkWireCallOutcome(r.outcome, callErr, r.exp, func() string { return fmt.Sprintf("%+v", resp) }, func() error {
		if err := sameJSON(resp, r.exp[responseKey]); err != nil {
			return fmt.Errorf("%s: %w", strings.ReplaceAll(responseKey, "_", " "), err)
		}
		return nil
	})
	if err != nil {
		return err
	}
	return r.checkAfterCall()
}

// generateSpeechStream runs a generate_speech_stream scenario: the chunks read until the end, an error or
// abandon_after_chunks, compared with expected.speech_chunks; the outcome; and the checks after the call.
func (r *wireScenarioRun) generateSpeechStream(ctx context.Context, speaker SpeechGenerator, present bool) error {
	if !present {
		return fmt.Errorf("no speech generator")
	}
	req, err := decodeWireRequest[SpeechRequest](r.sc, "unmarshal SpeechRequest")
	if err != nil {
		return err
	}
	received, abandoned, streamErr := readWireSpeechStream(ctx, speaker, req, r.sc)
	want := r.exp["speech_chunks"]
	if want == nil {
		want = []any{}
	}
	if err := sameJSON(joinAdjacentSpeechAudio(received), want); err != nil {
		return fmt.Errorf("speech chunks: %w", err)
	}
	err = r.checkOutcome(abandoned, streamErr, func() string { return "a stream that ended well" }, func() error { return nil })
	if err != nil {
		return err
	}
	return r.checkAfterCall()
}

// readWireSpeechStream reads a speech stream to its end or its error, or until abandon_after_chunks
// chunks have arrived, when it closes the stream and reports it abandoned.
func readWireSpeechStream(ctx context.Context, speaker SpeechGenerator, req SpeechRequest, sc map[string]any) (received []SpeechChunk, abandoned bool, streamErr error) {
	abandonAfter, abandon := jsonUint64(sc, "abandon_after_chunks")
	stream, err := speaker.GenerateSpeechStream(ctx, req)
	if err != nil {
		return nil, false, err
	}
	for {
		if abandon && uint64(len(received)) >= abandonAfter {
			_ = stream.Close()
			return received, true, nil
		}
		chunk, more, err := stream.Next()
		if err != nil {
			return received, false, err
		}
		if !more {
			return received, false, nil
		}
		received = append(received, chunk)
	}
}

// joinAdjacentSpeechAudio joins adjacent audio chunks of one media type: the pieces a reader gets from a
// body depend on the transport (spec §8.2).
func joinAdjacentSpeechAudio(received []SpeechChunk) []SpeechChunk {
	joined := []SpeechChunk{}
	for _, chunk := range received {
		audio, isAudio := chunk.(SpeechAudioChunk)
		if isAudio && len(joined) > 0 {
			if last, ok := joined[len(joined)-1].(SpeechAudioChunk); ok && last.MediaType == audio.MediaType {
				last.Data = append(slices.Clone(last.Data), audio.Data...)
				joined[len(joined)-1] = last
				continue
			}
		}
		joined = append(joined, chunk)
	}
	return joined
}

// listModels runs a list_models scenario: the outcome against expected.models or expected.error, and the
// checks after the call.
func (r *wireScenarioRun) listModels(ctx context.Context, provider Provider) error {
	models, listErr := provider.ListModels(ctx)
	err := checkWireCallOutcome(r.outcome, listErr, r.exp, func() string { return fmt.Sprintf("ok model list: %+v", models) },
		func() error { return sameWireModels(models, r.exp) })
	if err != nil {
		return err
	}
	return r.checkAfterCall()
}

// sameWireModels compares the listed models with expected.models, one by one in order.
func sameWireModels(models []ModelInfo, exp map[string]any) error {
	expModels, ok := jsonSlice(exp, "models")
	if !ok {
		return fmt.Errorf("expected.models must be an array")
	}
	if len(models) != len(expModels) {
		return fmt.Errorf("model count mismatch: got %d, exp %d", len(models), len(expModels))
	}
	for i, rawExp := range expModels {
		if err := sameWireModel(i, models[i], rawExp.(map[string]any)); err != nil {
			return err
		}
	}
	return nil
}

// sameWireModel compares models[i] with its expected entry: an absent field is one the provider does not
// publish.
func sameWireModel(i int, actual ModelInfo, em map[string]any) error {
	expID, _ := jsonString(em, "id")
	if actual.ID != expID {
		return fmt.Errorf("models[%d].id mismatch: got %q, exp %q", i, actual.ID, expID)
	}
	if expDN := optJSONString(em, "display_name"); !equalOptString(actual.DisplayName, expDN) {
		return fmt.Errorf("models[%d].display_name mismatch: got %v, exp %v", i, actual.DisplayName, expDN)
	}
	if expCW := optTCKUint64(em, "context_window"); !equalOptUint64(actual.ContextWindow, expCW) {
		return fmt.Errorf("models[%d].context_window mismatch: got %v, exp %v", i, actual.ContextWindow, expCW)
	}
	if expMO := optTCKUint64(em, "max_output"); !equalOptUint64(actual.MaxOutput, expMO) {
		return fmt.Errorf("models[%d].max_output mismatch: got %v, exp %v", i, actual.MaxOutput, expMO)
	}
	for _, f := range []struct {
		name string
		got  any
	}{
		{"input_modalities", actual.InputModalities},
		{"output_modalities", actual.OutputModalities},
		{"reasoning_efforts", actual.ReasoningEfforts},
		{"tool_use", actual.ToolUse},
		{"structured_outputs", actual.StructuredOutputs},
		{"web_search", actual.WebSearch},
		{"code_execution", actual.CodeExecution},
	} {
		got, _ := json.Marshal(f.got)
		want, _ := json.Marshal(em[f.name])
		if !bytes.Equal(got, want) {
			return fmt.Errorf("models[%d].%s mismatch: got %s, exp %s", i, f.name, got, want)
		}
	}
	return nil
}

// optTCKUint64 returns a pointer to the unsigned integer at key, or nil when the key is absent.
func optTCKUint64(m map[string]any, key string) *uint64 {
	if v, ok := jsonUint64(m, key); ok {
		return &v
	}
	return nil
}

// wireLlmCallResult is what a dispatch or dispatch_stream call gave the caller: the chunks received, whether
// the scenario abandoned the stream, and the response or error.
type wireLlmCallResult struct {
	received  []StreamingChunk
	abandoned bool
	resp      *LlmResponse
	err       error
}

// dispatch runs a unary or stream scenario: the request (with the MCP servers' credentials it names), the
// call, exactly the chunks the caller received, the outcome against expected.response or expected.error,
// and the checks after the call.
func (r *wireScenarioRun) dispatch(ctx context.Context, provider Provider, mode string) error {
	req, err := decodeWireRequest[LlmRequest](r.sc, "parse LlmRequest")
	if err != nil {
		return err
	}
	stopMCPTimers, err := setMCPAuthorization(req, r.sc["mcp_authorization"])
	if err != nil {
		return err
	}
	defer stopMCPTimers()

	chat, ok := provider.Chat()
	if ok == (r.outcome == "absent") {
		return fmt.Errorf("chat there: %v, expected outcome %q", ok, r.outcome)
	}
	if !ok {
		return r.checkAfterCall()
	}
	result := wireLlmCallResult{received: []StreamingChunk{}}
	switch mode {
	case "unary":
		result.resp, result.err = chat.Dispatch(ctx, req)
	case "stream":
		if err := streamWireLlm(ctx, chat, req, r.sc, &result); err != nil {
			return err
		}
	default:
		return fmt.Errorf("unknown mode %q", mode)
	}

	exp, err := withMintedIDs(r.exp, result.received, result.resp)
	if err != nil {
		return err
	}
	if err := sameWireChunks(result.received, exp); err != nil {
		return err
	}
	err = r.checkOutcome(result.abandoned, result.err, func() string { return fmt.Sprintf("ok response: %+v", result.resp) },
		func() error { return sameWireResponse(result.resp, exp) })
	if err != nil {
		return err
	}
	return r.checkAfterCall()
}

// streamWireLlm makes a dispatch_stream call. With abandon_after_chunks it reads that many chunks and
// closes the stream (a stream that ends sooner fails the scenario); otherwise it collects the stream, the
// consumer pausing pause_after_first_chunk_ms after the first chunk and cancelling the call after
// cancel_after_chunks chunks. pause_before_first_chunk_ms is a pause before
// the first read of either.
func streamWireLlm(ctx context.Context, chat Chat, req LlmRequest, sc map[string]any, result *wireLlmCallResult) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	stream, err := chat.DispatchStream(ctx, req)
	if err != nil {
		result.err = err
		return nil
	}
	if ms, ok := jsonUint64(sc, "pause_before_first_chunk_ms"); ok {
		time.Sleep(time.Duration(ms) * time.Millisecond)
	}
	if n, ok := jsonUint64(sc, "abandon_after_chunks"); ok {
		for i := uint64(0); i < n; i++ {
			chunk, more, err := stream.Next()
			if err != nil || !more {
				return fmt.Errorf("stream ended before %d chunks: %v", n, err)
			}
			result.received = append(result.received, chunk)
		}
		_ = stream.Close()
		result.abandoned = true
		return nil
	}
	pauseMs, pause := jsonUint64(sc, "pause_after_first_chunk_ms")
	cancelAfter, cancels := jsonUint64(sc, "cancel_after_chunks")
	result.resp, result.err = CollectStream(stream, func(chunk StreamingChunk) {
		result.received = append(result.received, chunk)
		if pause && len(result.received) == 1 {
			time.Sleep(time.Duration(pauseMs) * time.Millisecond)
		}
		if cancels && uint64(len(result.received)) == cancelAfter {
			cancel()
		}
	})
	return nil
}

// fillMinted is exp with each received id in the place of the {"minted": prefix} that stands for it, when it is
// the prefix and a UUID; it adds those ids to minted (spec §8.2).
func fillMinted(exp, got any, minted *[]string) any {
	switch e := exp.(type) {
	case []any:
		items, _ := got.([]any)
		filled := make([]any, len(e))
		for i, item := range e {
			var gotItem any
			if i < len(items) {
				gotItem = items[i]
			}
			filled[i] = fillMinted(item, gotItem, minted)
		}
		return filled
	case map[string]any:
		object, _ := got.(map[string]any)
		filled := make(map[string]any, len(e))
		for key, field := range e {
			filled[key] = fillMinted(field, object[key], minted)
		}
		stated, _ := jsonMap(e, "id")
		prefix, isMinted := jsonString(stated, "minted")
		if id, ok := jsonString(object, "id"); ok && isMinted {
			if rest, found := strings.CutPrefix(id, prefix); found && isValidUUID(rest) {
				*minted = append(*minted, id)
				filled["id"] = id
			}
		}
		return filled
	default:
		return exp
	}
}

// withMintedIDs is a chat case's expectation with its minted ids filled in: all different, and the same in the
// chunks and the response of a stream.
func withMintedIDs(exp map[string]any, received []StreamingChunk, resp *LlmResponse) (map[string]any, error) {
	filled := maps.Clone(exp)
	var streamed, answered []string
	if want, ok := jsonSlice(exp, "chunks"); ok {
		got, err := asJSONValue(received)
		if err != nil {
			return nil, err
		}
		filled["chunks"] = fillMinted(want, got, &streamed)
	}
	if want, ok := jsonMap(exp, "response"); ok && resp != nil {
		got, err := asJSONValue(resp)
		if err != nil {
			return nil, err
		}
		filled["response"] = fillMinted(want, got, &answered)
		if len(received) > 0 && !slices.Equal(streamed, answered) {
			return nil, fmt.Errorf("minted ids of the chunks %v, of the response %v", streamed, answered)
		}
	}
	for _, ids := range [][]string{streamed, answered} {
		if len(slices.Compact(slices.Sorted(slices.Values(ids)))) != len(ids) {
			return nil, fmt.Errorf("a minted id twice: %v", ids)
		}
	}
	return filled, nil
}

// asJSONValue is v as the JSON it is written as.
func asJSONValue(v any) (any, error) {
	raw, err := marshalJSONNoEscape(v)
	if err != nil {
		return nil, err
	}
	var out any
	err = json.Unmarshal(raw, &out)
	return out, err
}

// sameWireChunks compares exactly the chunks the caller received, before an error too, with
// expected.chunks; a case without any says so by leaving `expected.chunks` out.
func sameWireChunks(received []StreamingChunk, exp map[string]any) error {
	expChunks := []StreamingChunk{}
	expChunkVals, _ := jsonSlice(exp, "chunks")
	for _, v := range expChunkVals {
		b, _ := marshalJSONNoEscape(v)
		chunk, err := UnmarshalStreamingChunk(b)
		if err != nil {
			return fmt.Errorf("parse expected chunk: %w", err)
		}
		expChunks = append(expChunks, chunk)
	}
	if !reflect.DeepEqual(received, expChunks) {
		got, _ := marshalJSONNoEscape(received)
		want, _ := marshalJSONNoEscape(expChunks)
		return fmt.Errorf("chunks mismatch\ngot: %s\nexp: %s", got, want)
	}
	return nil
}

// sameWireResponse compares a call's response with expected.response, which a case about something else (the
// limiter's events) may leave unstated.
func sameWireResponse(resp *LlmResponse, exp map[string]any) error {
	if _, stated := exp["response"]; !stated {
		return nil
	}
	expRespBytes, _ := marshalJSONNoEscape(exp["response"])
	var expResp LlmResponse
	if err := json.Unmarshal(expRespBytes, &expResp); err != nil {
		return fmt.Errorf("parse expected response: %w", err)
	}
	if !canonicalEqual(resp, expResp) {
		gotPretty, _ := json.MarshalIndent(resp, "", "  ")
		expPretty, _ := json.MarshalIndent(expResp, "", "  ")
		return fmt.Errorf("response mismatch\ngot: %s\nexp: %s", gotPretty, expPretty)
	}
	return nil
}

func exp0(sc map[string]any) map[string]any {
	exp, _ := jsonMap(sc, "expected")
	return exp
}

// isSubset reports whether every key of expected is present in actual with a subset match; anything
// that is not an object must be equal.
func isSubset(expected, actual any) bool {
	expObj, isObj := expected.(map[string]any)
	if !isObj {
		if n, isNumber := expected.(json.Number); isNumber {
			f, err := n.Float64()
			return err == nil && reflect.DeepEqual(f, actual)
		}
		return reflect.DeepEqual(expected, actual)
	}
	actObj, ok := actual.(map[string]any)
	if !ok {
		return false
	}
	for k, v := range expObj {
		av, present := actObj[k]
		if !present || !isSubset(v, av) {
			return false
		}
	}
	return true
}

func eventAsJSON(event any) (map[string]any, error) {
	raw, err := json.Marshal(event)
	if err != nil {
		return nil, err
	}
	var out map[string]any
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, err
	}
	return out, nil
}

// hasUnstated reports whether an event has one of fields that its case does not state: an unexpected one
// fails the case.
func hasUnstated(exp any, got map[string]any, fields ...string) bool {
	want, _ := exp.(map[string]any)
	return slices.ContainsFunc(fields, func(f string) bool {
		_, stated := want[f]
		return !stated && got[f] != nil
	})
}

// checkObserver compares the events a recording observer saw with expected.observer (spec §6.5):
// the attempt events exactly in count and each as a subset, exactly one call event as a subset with
// has_ttft standing in for ttft_ms, and no event carrying the credential.
func checkObserver(rec *recordingObserver, exp map[string]any, secret string) error {
	obs, ok := jsonMap(exp, "observer")
	if !ok {
		return nil
	}
	rec.mu.Lock()
	attempts := append([]AttemptEndEvent(nil), rec.attempts...)
	calls := append([]CallEndEvent(nil), rec.calls...)
	rec.mu.Unlock()

	expAttempts, _ := jsonSlice(obs, "attempts")
	if err := checkObserverAttempts(attempts, expAttempts); err != nil {
		return err
	}
	if len(calls) != 1 {
		return fmt.Errorf("observer: expected exactly one call event, got %d", len(calls))
	}
	for i, a := range attempts {
		if a.CallID != calls[0].CallID {
			return fmt.Errorf("observer: attempt[%d].call_id %d differs from call_end.call_id %d", i, a.CallID, calls[0].CallID)
		}
	}
	call, err := eventAsJSON(calls[0])
	if err != nil {
		return err
	}
	call["has_ttft"] = calls[0].TTFTMs != nil
	call["has_usage"] = calls[0].Usage != nil
	if expCall, ok := obs["call_end"]; ok {
		// A stated usage is compared exactly, and one that the case states in no way fails it.
		expObj, _ := expCall.(map[string]any)
		expUsage, statesUsage := expObj["usage"]
		_, statesHas := expObj["has_usage"]
		usageDiffers := statesUsage && !canonicalEqual(call["usage"], expUsage) ||
			!statesUsage && !statesHas && calls[0].Usage != nil
		if usageDiffers || hasUnstated(expCall, call, "error_kind", "timeout_phase") || !isSubset(expCall, call) {
			return fmt.Errorf("observer: call_end mismatch\ngot: %v\nexp: %v", call, expCall)
		}
	}
	if secret != "" {
		all, _ := json.Marshal([]any{attempts, calls})
		if strings.Contains(string(all), secret) {
			return fmt.Errorf("observer: an event carries the credential")
		}
	}
	return nil
}

// checkObserverAttempts compares the attempt events with expected.observer.attempts: the same count,
// each a subset with has_queued_ms standing in for queued_ms, and its safe_headers exactly.
func checkObserverAttempts(attempts []AttemptEndEvent, expAttempts []any) error {
	if len(attempts) != len(expAttempts) {
		return fmt.Errorf("observer: expected %d attempt events, got %d: %+v", len(expAttempts), len(attempts), attempts)
	}
	for i, expAttempt := range expAttempts {
		got, err := eventAsJSON(attempts[i])
		if err != nil {
			return err
		}
		got["has_queued_ms"] = attempts[i].QueuedMs != nil
		// safe_headers is compared exactly: a header outside the allowlist must be absent (§6.3).
		expObj, _ := expAttempt.(map[string]any)
		expHeaders, statesHeaders := expObj["safe_headers"]
		headersDiffer := statesHeaders && !reflect.DeepEqual(expHeaders, got["safe_headers"])
		if headersDiffer || hasUnstated(expAttempt, got, "http_status", "retry") || !isSubset(expAttempt, got) {
			return fmt.Errorf("observer: attempt[%d] mismatch\ngot: %v\nexp: %v", i, got, expAttempt)
		}
	}
	return nil
}

func equalOptString(a, b *string) bool {
	if a == nil && b == nil {
		return true
	}
	if a == nil || b == nil {
		return false
	}
	return *a == *b
}

func equalOptUint64(a, b *uint64) bool {
	if a == nil && b == nil {
		return true
	}
	if a == nil || b == nil {
		return false
	}
	return *a == *b
}

// verifyExpectedProviderError compares an error with a case's expected error: its kind, and the fields
// of that kind the case states.
func verifyExpectedProviderError(callErr error, expErr map[string]any) error {
	var pe *LlmProviderError
	if !errors.As(callErr, &pe) {
		return fmt.Errorf("expected *LlmProviderError, got %T: %v", callErr, callErr)
	}
	expKind, _ := jsonString(expErr, "kind")
	if pe.KindStr() != expKind {
		return fmt.Errorf("error kind mismatch: expected %q, got %q (%v)", expKind, pe.KindStr(), pe)
	}
	switch pe.Kind {
	case ErrKindCapabilityUnsupported:
		return sameExpectedErrorString(expErr, "capability", string(pe.Capability))
	case ErrKindContextExceeded:
		return sameExpectedErrorString(expErr, "model", pe.Model)
	case ErrKindTransient:
		if err := sameExpectedErrorStatus(expErr, pe.Status); err != nil {
			return err
		}
		return sameExpectedErrorString(expErr, "detail", pe.Message)
	case ErrKindStatus:
		if err := sameExpectedErrorStatus(expErr, pe.Status); err != nil {
			return err
		}
		return sameExpectedErrorString(expErr, "message", pe.Message)
	case ErrKindFiltered:
		if err := sameJSON(pe.Reason, expErr["reason"]); err != nil {
			return fmt.Errorf("reason: %w", err)
		}
	case ErrKindUpstreamTimeout:
		return sameExpectedErrorString(expErr, "phase", string(pe.Phase))
	case ErrKindRateLimited:
		if err := sameExpectedErrorString(expErr, "reason", string(pe.RateLimitReason)); err != nil {
			return err
		}
		wantSec, stated := jsonUint64(expErr, "retry_after_seconds")
		if stated != (pe.RetryAfterSeconds != nil) || stated && *pe.RetryAfterSeconds != wantSec {
			return fmt.Errorf("retry_after_seconds mismatch: got %v, stated %v: %d", pe.RetryAfterSeconds, stated, wantSec)
		}
		// A case with a provider text states it.
		if want, _ := jsonString(expErr, "message"); pe.Message != want {
			return fmt.Errorf("message mismatch: got %q, want %q", pe.Message, want)
		}
	case ErrKindConfiguration:
		return sameExpectedErrorString(expErr, "message", pe.Message)
	case ErrKindCancelled, ErrKindParse, ErrKindHTTP, ErrKindInternal:
		// The kind is all a case states of these.
	}
	return nil
}

// sameExpectedErrorString compares an error's field with expErr[key] when the case states it.
func sameExpectedErrorString(expErr map[string]any, key, got string) error {
	if want, ok := jsonString(expErr, key); ok && got != want {
		return fmt.Errorf("%s mismatch: got %q, exp %q", key, got, want)
	}
	return nil
}

// sameExpectedErrorStatus compares an error's HTTP status with expErr.status; a case that states none expects none.
func sameExpectedErrorStatus(expErr map[string]any, got uint16) error {
	if want, _ := jsonUint64(expErr, "status"); uint64(got) != want {
		return fmt.Errorf("status mismatch: got %d, exp %d", got, want)
	}
	return nil
}

func TestTCKConformance100Percent(t *testing.T) {
	root := repoRoot(t)
	serverURL := startTCKServer(t, root)

	passed := []string{}
	failed := []string{}

	runProfileVectors(t, root, &passed, &failed)
	runCredentialVectors(t, root, &passed, &failed)
	runClientTLSVectors(t, root, &passed, &failed)
	runRoutingVectors(t, root, &passed, &failed)
	runReconcileVectors(t, root, &passed, &failed)
	runSSEVectors(t, root, &passed, &failed)
	runAggregatorVectors(t, root, &passed, &failed)
	runSchemaVectors(t, root, &passed, &failed)
	runRetryVectors(t, root, &passed, &failed)
	runLimiterVectors(t, root, &passed, &failed)
	runSafeHeaderVectors(t, root, &passed, &failed)
	runCassetteVectors(t, root, &passed, &failed)
	runRequestDecodingVectors(t, root, &passed, &failed)
	runJSONFormVectors(t, root, &passed, &failed)
	runDecisionVectors(t, root, &passed, &failed)
	runCassetteReplayVectors(t, root, &passed, &failed)
	runResponseHelperVectors(t, root, &passed, &failed)
	runMessageHelperVectors(t, root, &passed, &failed)
	runWireSuites(t, root, serverURL, &passed, &failed)

	report := map[string]any{
		"spec_version":   "0.3",
		"language":       "go",
		"passed":         passed,
		"failed":         failed,
		"not_applicable": []string{},
	}
	reportBytes, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		t.Fatalf("marshal report: %v", err)
	}
	reportPath := filepath.Join(root, "tck-report-go.json")
	if err := os.WriteFile(reportPath, append(reportBytes, '\n'), 0o644); err != nil {
		t.Fatalf("write tck-report-go.json: %v", err)
	}

	if len(failed) > 0 {
		t.Fatalf("TCK failed %d case(s): %v", len(failed), failed)
	}

	manifestDoc := loadJSONFile(t, filepath.Join(root, "tck", "manifest.json"))
	suites, _ := jsonSlice(manifestDoc, "suites")
	expectedCount := 0
	for _, rawSuite := range suites {
		suite, _ := rawSuite.(map[string]any)
		cases, _ := jsonSlice(suite, "cases")
		expectedCount += len(cases)
	}
	if expectedCount == 0 {
		t.Fatalf("manifest.json reported 0 expected cases")
	}
	if len(passed) != expectedCount {
		t.Fatalf("expected %d passed TCK cases from manifest.json, got %d", expectedCount, len(passed))
	}

	cmd := exec.Command(
		"python3",
		filepath.Join(root, "tck", "verify_parity.py"),
		"--manifest", filepath.Join(root, "tck", "manifest.json"),
		"--repo-root", root,
		"--reports", reportPath,
	)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("parity gate failed: %v\n%s", err, string(out))
	}
	t.Log(strings.TrimSpace(string(out)))
}

func TestCassetteRecordingAndReplayRoundtrip(t *testing.T) {
	root := repoRoot(t)
	serverURL := startTCKServer(t, root)

	beginBody, _ := json.Marshal(map[string]string{"scenario_id": "wire/openai-chat/loopback-authless-unary"})
	resp, err := http.Post(serverURL+"/__tck/session", "application/json", bytes.NewReader(beginBody))
	if err != nil {
		t.Fatalf("begin session: %v", err)
	}
	defer resp.Body.Close()
	var begin map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&begin); err != nil {
		t.Fatalf("decode begin: %v", err)
	}
	baseURL := begin["base_url"].(string)

	profile, err := NewProviderProfile(ProviderProfileParams{
		ID:      "ollama-local",
		Kind:    ProviderKindOpenAICompatible,
		BaseURL: &baseURL,
	})
	if err != nil {
		t.Fatalf("NewProviderProfile: %v", err)
	}
	inner, err := CreateProvider(profile, nil, DefaultClientOptions())
	if err != nil {
		t.Fatalf("CreateProvider: %v", err)
	}
	recorder := NewRecordingProvider(inner)

	temp := 0.2
	req := LlmRequest{
		Model:          "qwen3-coder",
		Messages:       []Message{UserMessage("Hello local")},
		MaxTokens:      64,
		Tools:          []ToolDefinition{},
		ResponseFormat: ResponseFormatAuto{},
		Sampling:       Sampling{Temperature: &temp},
	}

	liveResp, err := chatOf(t, recorder).Dispatch(context.Background(), req)
	if err != nil {
		t.Fatalf("live dispatch: %v", err)
	}

	cassette := recorder.IntoCassette("local-echo")
	// Verify JSON serialization round-trip of LlmCassette.
	rawCassette, err := json.Marshal(cassette)
	if err != nil {
		t.Fatalf("marshal cassette: %v", err)
	}
	var roundtripped LlmCassette
	if err := json.Unmarshal(rawCassette, &roundtripped); err != nil {
		t.Fatalf("unmarshal cassette: %v", err)
	}

	replayer := NewReplayProvider(ProviderKindOpenAICompatible, roundtripped)
	replayResp, err := chatOf(t, replayer).Dispatch(context.Background(), req)
	if err != nil {
		t.Fatalf("replay dispatch: %v", err)
	}
	if !canonicalEqual(liveResp, replayResp) {
		t.Fatalf("replay mismatch:\nlive:   %+v\nreplay: %+v", liveResp, replayResp)
	}
	// Replay itself (FIFO, the miss, the refusals) is pinned by the cassette replay vectors.
}

// requireCanaryHandles fails the test on the first value of a closed vocabulary that handled leaves out.
func requireCanaryHandles[T comparable](t *testing.T, name string, all []T, handled ...T) {
	t.Helper()
	for _, v := range all {
		if !slices.Contains(handled, v) {
			t.Fatalf("unhandled %s: %v", name, v)
		}
	}
}

// requireCanaryHandlesVariants fails the test on the first value of a sealed sum type whose variant
// variants leaves out. Each variant is a value of the sum type, so naming a type that is not one of its
// variants does not compile.
func requireCanaryHandlesVariants[T any](t *testing.T, name string, values []T, variants ...T) {
	t.Helper()
	for _, v := range values {
		if !slices.ContainsFunc(variants, func(variant T) bool { return reflect.TypeOf(variant) == reflect.TypeOf(v) }) {
			t.Fatalf("unhandled %s: %T", name, v)
		}
	}
}

func TestClosedVocabularyExhaustiveCanaries(t *testing.T) {
	requireCanaryHandles(t, "ProviderKind", AllProviderKinds(),
		ProviderKindOpenAI, ProviderKindOpenAICompatible, ProviderKindGemini, ProviderKindAnthropic, ProviderKindOpenRouter,
		ProviderKindSystemOne)
	requireCanaryHandles(t, "QuestionType", AllQuestionTypes(), QuestionTypeYesNo, QuestionTypeChoice, QuestionTypeScore)
	requireCanaryHandles(t, "UpstreamTimeoutPhase", AllUpstreamTimeoutPhases(),
		TimeoutPhaseRequestDeadline, TimeoutPhaseAwaitingResponse, TimeoutPhaseStreamIdle)
	requireCanaryHandles(t, "ProviderAuthMode", AllProviderAuthModes(),
		AuthModeUnspecified, AuthModeAPIKey, AuthModeOAuthBearer, AuthModeGCPADC)
	requireCanaryHandles(t, "Role", AllRoles(), RoleSystem, RoleUser, RoleAssistant)
	requireCanaryHandles(t, "ReasoningEffort", AllReasoningEfforts(),
		ReasoningNone, ReasoningMinimal, ReasoningLow, ReasoningMedium, ReasoningHigh, ReasoningXhigh, ReasoningMax)
	requireCanaryHandles(t, "ComputerEnvironment", AllComputerEnvironments(),
		ComputerEnvironmentBrowser, ComputerEnvironmentMobile, ComputerEnvironmentDesktop)
	requireCanaryHandles(t, "ImageBackground", AllImageBackgrounds(), ImageBackgroundOpaque, ImageBackgroundTransparent)
	requireCanaryHandles(t, "ImageFormat", AllImageFormats(), ImageFormatPNG, ImageFormatJPEG, ImageFormatWebP)
	requireCanaryHandles(t, "SpeechFormat", AllSpeechFormats(), SpeechFormatWAV, SpeechFormatPCM, SpeechFormatMP3,
		SpeechFormatOpus, SpeechFormatAAC, SpeechFormatFLAC)
	requireCanaryHandles(t, "ReasoningField", AllReasoningFields(), ReasoningFieldReasoningContent, ReasoningFieldReasoning, ReasoningFieldContent)
	requireCanaryHandles(t, "ChatCapability", AllChatCapabilities(),
		CapabilityStreaming, CapabilityToolUse, CapabilityStructuredOutputs, CapabilityPromptCaching,
		CapabilityWebSearch, CapabilityWebFetch, CapabilityCodeExecution, CapabilityFileSearch,
		CapabilityMCP, CapabilityToolSearch, CapabilityComputerUse, CapabilityMultipleOpeningSystemMessages,
		CapabilityLaterSystemMessage)
	requireCanaryHandles(t, "RateLimitReason", AllRateLimitReasons(),
		RateLimitReasonRate, RateLimitReasonQuota, RateLimitReasonLimiter)
	requireCanaryHandles(t, "AimdKey", AllAimdKeys(), AimdKeyProviderModel, AimdKeyProvider)
	requireCanaryHandles(t, "RetrySource", AllRetrySources(), RetrySourceRetryAfter, RetrySourceBackoff)
	requireCanaryHandlesVariants[RetryDecision](t, "RetryDecision", []RetryDecision{RetryDecisionStop{}, RetryDecisionRetry{}},
		RetryDecisionStop{}, RetryDecisionRetry{})
	requireCanaryHandlesVariants[Admission](t, "Admission", []Admission{AdmissionAdmitted{}, AdmissionQueued{}, AdmissionRefused{}},
		AdmissionAdmitted{}, AdmissionQueued{}, AdmissionRefused{})
	requireCanaryHandles(t, "LlmProviderErrorKind", AllLlmProviderErrorKinds(),
		ErrKindCancelled, ErrKindConfiguration, ErrKindCapabilityUnsupported, ErrKindContextExceeded,
		ErrKindFiltered, ErrKindRateLimited, ErrKindTransient, ErrKindUpstreamTimeout,
		ErrKindStatus, ErrKindParse, ErrKindHTTP, ErrKindInternal)
	requireCanaryHandles(t, "ProfileErrorKind", AllProfileErrorKinds(),
		ProfileErrUnknownField, ProfileErrInvalidID,
		ProfileErrMissingBaseURL, ProfileErrInvalidBaseURL,
		ProfileErrInsecureBaseURL, ProfileErrInvalidAzureConfig, ProfileErrFieldNotHonoured)
	requireCanaryHandles(t, "ModelRouteErrorKind", AllModelRouteErrorKinds(),
		RouteErrNotInCatalog, RouteErrNoConfiguredProvider, RouteErrAmbiguousProvider)
	requireCanaryHandles(t, "AggregatorErrorKind", AllAggregatorErrorKinds(),
		AggErrOverlappingToolUseStart, AggErrUnstartedToolUseDelta, AggErrUnstartedToolUseSignature,
		AggErrUnstartedToolUseStop, AggErrInvalidToolArgs, AggErrMissingFinishReason, AggErrUnterminatedToolUse)

	safety := []SafetyCategory{
		SafetyCategorySafety{},
		SafetyCategoryRecitation{},
		SafetyCategoryBlocklist{},
		SafetyCategoryProhibitedContent{},
		SafetyCategorySensitivePII{},
		SafetyCategoryCyber{},
		SafetyCategoryBio{},
		SafetyCategoryFrontierLLM{},
		SafetyCategoryGeneralHarms{},
		SafetyCategoryOther{Reason: "x"},
	}
	requireCanaryHandlesVariants[SafetyCategory](t, "SafetyCategory", safety,
		SafetyCategorySafety{}, SafetyCategoryRecitation{}, SafetyCategoryBlocklist{},
		SafetyCategoryProhibitedContent{}, SafetyCategorySensitivePII{},
		SafetyCategoryCyber{}, SafetyCategoryBio{}, SafetyCategoryFrontierLLM{},
		SafetyCategoryGeneralHarms{}, SafetyCategoryOther{})

	finishReasons := []FinishReason{
		FinishReasonEndTurn{},
		FinishReasonMaxTokens{},
		FinishReasonStopSequence{},
		FinishReasonToolUse{},
		FinishReasonPaused{},
		FinishReasonMalformedOutput{},
		FinishReasonFiltered{Reason: SafetyCategorySafety{}},
	}
	requireCanaryHandlesVariants[FinishReason](t, "FinishReason", finishReasons,
		FinishReasonEndTurn{}, FinishReasonMaxTokens{}, FinishReasonStopSequence{},
		FinishReasonToolUse{}, FinishReasonPaused{}, FinishReasonMalformedOutput{},
		FinishReasonFiltered{})

	rfs := []ResponseFormat{
		ResponseFormatAuto{},
		ResponseFormatJSONSchema{Name: "n", Schema: map[string]any{}},
	}
	requireCanaryHandlesVariants[ResponseFormat](t, "ResponseFormat", rfs, ResponseFormatAuto{}, ResponseFormatJSONSchema{})

	tcs := []ToolChoice{
		ToolChoiceAuto{},
		ToolChoiceNone{},
		ToolChoiceRequired{},
		ToolChoiceTool{Name: "f"},
	}
	requireCanaryHandlesVariants[ToolChoice](t, "ToolChoice", tcs, ToolChoiceAuto{}, ToolChoiceNone{}, ToolChoiceRequired{}, ToolChoiceTool{})

	blocks := []ContentBlock{
		TextBlock{Text: "a"},
		ToolUseBlock{ID: "1", Name: "n", Input: map[string]any{}},
		ToolResultBlock{ToolUseID: "1", Output: "ok", IsError: false},
		ThinkingBlock{Text: "t"},
		RedactedThinkingBlock{Data: "d"},
		ProviderToolBlock{Provider: ProviderKindAnthropic, Data: map[string]any{}},
		ImageBlock{Source: URLSource{URL: "https://example.com/a.png"}},
		DocumentBlock{Source: Base64Source{MediaType: "application/pdf", Data: "JVBERg=="}},
	}
	requireCanaryHandlesVariants[ContentBlock](t, "ContentBlock", blocks,
		TextBlock{}, ImageBlock{}, DocumentBlock{}, ToolUseBlock{}, ToolResultBlock{}, ThinkingBlock{}, RedactedThinkingBlock{}, ProviderToolBlock{})

	providerTools := []ProviderTool{WebSearchTool{}, WebFetchTool{}, CodeExecutionTool{}, FileSearchTool{}, MCPTool{}, ToolSearchTool{}}
	requireCanaryHandlesVariants[ProviderTool](t, "ProviderTool", providerTools,
		WebSearchTool{}, WebFetchTool{}, CodeExecutionTool{}, FileSearchTool{}, MCPTool{}, ToolSearchTool{})

	sources := []MediaSource{
		Base64Source{MediaType: "image/png", Data: "iVBORw=="},
		URLSource{URL: "https://example.com/a.png"},
	}
	requireCanaryHandlesVariants[MediaSource](t, "MediaSource", sources, Base64Source{}, URLSource{})

	chunks := []StreamingChunk{
		TextDeltaChunk{Text: "a"},
		TextStopChunk{},
		TextSignatureChunk{Signature: "s"},
		CitationChunk{Citation: Citation{URL: new("https://example.com")}},
		ProviderToolChunk{Provider: ProviderKindOpenAI, Data: map[string]any{}},
		ThinkingDeltaChunk{Text: "t"},
		ThinkingSignatureChunk{Signature: "s"},
		ThinkingEncryptedChunk{Encrypted: "e"},
		ThinkingStopChunk{},
		RedactedThinkingChunk{Data: "d"},
		ToolUseStartChunk{ID: "1", Name: "f"},
		ToolUseDeltaChunk{PartialArgs: "{}"},
		ToolUseSignatureChunk{Signature: "s"},
		ToolUseStopChunk{},
		MessageDeltaChunk{FinishReason: FinishReasonEndTurn{}},
		ModelIDChunk{Model: "m"},
		UpstreamRouteChunk{Route: UpstreamRoute{}},
	}
	requireCanaryHandlesVariants[StreamingChunk](t, "StreamingChunk", chunks,
		TextDeltaChunk{}, TextStopChunk{}, TextSignatureChunk{}, CitationChunk{}, ProviderToolChunk{},
		ThinkingDeltaChunk{}, ThinkingSignatureChunk{}, ThinkingEncryptedChunk{},
		ThinkingStopChunk{}, RedactedThinkingChunk{}, ToolUseStartChunk{}, ToolUseDeltaChunk{}, ToolUseSignatureChunk{},
		ToolUseStopChunk{}, MessageDeltaChunk{}, ModelIDChunk{}, UpstreamRouteChunk{})

	requireCanaryHandlesVariants[SpeechChunk](t, "SpeechChunk",
		[]SpeechChunk{SpeechAudioChunk{Data: []byte{1}, MediaType: "audio/pcm"}, SpeechEndChunk{}},
		SpeechAudioChunk{}, SpeechEndChunk{})

	operations := []Operation{OperationDispatch, OperationDispatchStream, OperationListModels, OperationEmbed,
		OperationTranscribe, OperationGenerateImage, OperationGenerateSpeech, OperationGenerateSpeechStream, OperationDecide}
	requireCanaryHandles(t, "Operation", operations,
		OperationDispatch, OperationDispatchStream, OperationListModels, OperationEmbed, OperationTranscribe,
		OperationGenerateImage, OperationGenerateSpeech, OperationGenerateSpeechStream, OperationDecide)

	parts := []StatePart{
		TextPart{Text: "x"},
		JSONPart{Value: map[string]any{}},
		ImagePart{Source: URLSource{URL: "https://example.com/a.png"}},
	}
	requireCanaryHandlesVariants[StatePart](t, "StatePart", parts, TextPart{}, JSONPart{}, ImagePart{})
	requireCanaryHandlesVariants[DecisionState](t, "DecisionState",
		[]DecisionState{TextState{Text: "x"}, JSONState{Value: map[string]any{}}, PartsState{Parts: parts}},
		TextState{}, JSONState{}, PartsState{})
	requireCanaryHandlesVariants[Question](t, "Question",
		[]Question{
			YesNoQuestion{ID: "a", Instructions: "x"},
			ChoiceQuestion{ID: "b", Instructions: "x", Options: []ChoiceOption{{Name: "p"}, {Name: "q"}}},
			ScoreQuestion{ID: "c", Instructions: "x", Levels: []string{"low", "high"}},
		},
		YesNoQuestion{}, ChoiceQuestion{}, ScoreQuestion{})
	requireCanaryHandlesVariants[Answer](t, "Answer",
		[]Answer{YesNoAnswer{ID: "a"}, ChoiceAnswer{ID: "b"}, ScoreAnswer{ID: "c"}, RefusedAnswer{ID: "d"}},
		YesNoAnswer{}, ChoiceAnswer{}, ScoreAnswer{}, RefusedAnswer{})
}

func TestReviewRegressionsFailClosed(t *testing.T) {
	t.Run("unknown fields and malformed profiles", reviewRegressionUnknownFieldsFailClosed)
	t.Run("hostile Vertex project and location", reviewRegressionHostileGCPADCRefused)
	t.Run("SSE line cap", reviewRegressionSSELineCap)
	t.Run("conflicting aliases", reviewRegressionConflictingAliasesFailClosed)
	t.Run("credential redaction and wipe", reviewRegressionCredentialRedactedAndWiped)
	t.Run("safe header allowlist", reviewRegressionSafeHeaderAllowlist)
	t.Run("chat thinking replay and block placement", reviewRegressionChatThinkingReplay)
}

// 1. Unknown fields on core request/sampling structs must fail closed, and so must a profile with a
// duplicate JSON key or an IPv4-mapped loopback base URL.
func reviewRegressionUnknownFieldsFailClosed(t *testing.T) {
	var req LlmRequest
	err := json.Unmarshal([]byte(`{
		"model": "gpt-6.2-sol",
		"messages": [{"role": "user", "content": [{"kind": "text", "text": "hi"}]}],
		"max_tokens": 64,
		"sampling": {"temprature": 0.2}
	}`), &req)
	if err == nil || !strings.Contains(err.Error(), "unknown field") {
		t.Fatalf("expected unknown field error on Sampling, got: %v", err)
	}

	if _, err := ParseProviderProfileJSON([]byte(`{"id":"dup","kind":"openai","kind":"gemini"}`)); err == nil {
		t.Fatalf("expected duplicate JSON key error in ParseProviderProfileJSON")
	}
	if _, err := ParseProviderProfileJSON([]byte(`{"id":"v4mapped","kind":"openai_compatible","base_url":"http://[::ffff:127.0.0.1]:8080"}`)); err == nil {
		t.Fatalf("expected insecure_base_url for IPv4-mapped loopback [::ffff:127.0.0.1]")
	} else {
		var perr *ProfileError
		if !errors.As(err, &perr) || perr.Kind != ProfileErrInsecureBaseURL {
			t.Fatalf("expected ProfileErrInsecureBaseURL, got: %v", err)
		}
	}

	// Unknown field on LlmRequest itself.
	err = json.Unmarshal([]byte(`{
		"model": "gpt-6.2-sol",
		"messages": [{"role": "user", "content": [{"kind": "text", "text": "hi"}]}],
		"max_tokens": 64,
		"extra_knob": true
	}`), &req)
	if err == nil || !strings.Contains(err.Error(), "unknown field") {
		t.Fatalf("expected unknown field error on LlmRequest, got: %v", err)
	}

	// Unknown field on ModelSpec.
	var spec ModelSpec
	err = json.Unmarshal([]byte(`{
		"provider": "openai",
		"id": "m1",
		"context_window": 1000,
		"max_output": 100,
		"capabilities": ["streaming"],
		"rogue": 1
	}`), &spec)
	if err == nil || !strings.Contains(err.Error(), "unknown field") {
		t.Fatalf("expected unknown field error on ModelSpec, got: %v", err)
	}
}

// 2. Hostile Vertex project/location values must be rejected in NewGCPADCCredential.
func reviewRegressionHostileGCPADCRefused(t *testing.T) {
	tok := "tok"
	if _, err := NewGCPADCCredential("my-proj", "attacker.example/x", &tok); err == nil {
		t.Fatal("expected error for hostile location")
	}
	if _, err := NewGCPADCCredential("../evil", "us-central1", &tok); err == nil {
		t.Fatal("expected error for hostile project")
	}
	validADC, err := NewGCPADCCredential("my-proj-1", "us-central1", &tok)
	if err != nil {
		t.Fatalf("expected valid gcp_adc, got: %v", err)
	}
	defer validADC.Close()
}

// 3. An SSE line of exactly the cap ending with CRLF must succeed; one byte more must fail.
func reviewRegressionSSELineCap(t *testing.T) {
	parser := NewSSEParser()
	exactLine := make([]byte, MaxSSELineBytes+4)
	copy(exactLine, "data: ")
	for i := 6; i < MaxSSELineBytes; i++ {
		exactLine[i] = 'a'
	}
	copy(exactLine[MaxSSELineBytes:], "\r\n\r\n")
	events, err := parser.PushBytes(exactLine)
	if err != nil {
		t.Fatalf("a CRLF line of exactly the cap must succeed, got: %v", err)
	}
	if len(events) != 1 || len(events[0].Data) != MaxSSELineBytes-6 {
		t.Fatalf("unexpected SSE output at the line cap: len=%d dataLen=%d", len(events), len(events[0].Data))
	}

	parser2 := NewSSEParser()
	overLine := make([]byte, MaxSSELineBytes+3)
	copy(overLine, "data: ")
	for i := 6; i < MaxSSELineBytes+1; i++ {
		overLine[i] = 'a'
	}
	copy(overLine[MaxSSELineBytes+1:], "\r\n")
	if _, err := parser2.PushBytes(overLine); !errors.Is(err, ErrSSELineTooLong) {
		t.Fatalf("expected ErrSSELineTooLong, got: %v", err)
	}
}

// 4. Conflicting canonical_model aliases on the same profile must fail closed as AmbiguousProvider.
func reviewRegressionConflictingAliasesFailClosed(t *testing.T) {
	dupProfile, err := NewProviderProfile(ProviderProfileParams{
		ID:   "dup",
		Kind: ProviderKindOpenAI,
	})
	if err != nil {
		t.Fatalf("NewProviderProfile: %v", err)
	}
	var catalog []ModelSpec
	if err := json.Unmarshal([]byte(`[
		{
			"id": "m-one",
			"aliases": ["shared"],
			"provider": "openai",
			"display_name": "One",
			"context_window": 128000,
			"max_output": 4096,
			"capabilities": ["streaming"]
		},
		{
			"id": "m-two",
			"aliases": ["shared"],
			"provider": "openai",
			"display_name": "Two",
			"context_window": 128000,
			"max_output": 4096,
			"capabilities": ["streaming"]
		}
	]`), &catalog); err != nil {
		t.Fatalf("unmarshal catalog: %v", err)
	}
	_, err = ResolveModelRoute("shared", catalog, []*ProviderProfile{dupProfile})
	var routeErr *ModelRouteError
	if !errors.As(err, &routeErr) || routeErr.Kind != RouteErrAmbiguousProvider {
		t.Fatalf("expected AmbiguousProvider, got: %v", err)
	}

	// RefuseAmbiguousRoutes allows unserved models and succeeds when unique canonical IDs resolve cleanly.
	if err := RefuseAmbiguousRoutes(catalog, []*ProviderProfile{dupProfile}); err != nil {
		t.Fatalf("expected RefuseAmbiguousRoutes ok for single profile, got: %v", err)
	}
}

// 5. Credential redaction in slog, MarshalJSON refusal, and Close() zeroing backing bytes.
func reviewRegressionCredentialRedactedAndWiped(t *testing.T) {
	cred, err := NewAPIKeyCredential("sk-zeroize-canary-123456")
	if err != nil {
		t.Fatalf("NewAPIKeyCredential: %v", err)
	}
	backingRef := cred.secret.b
	var logBuf bytes.Buffer
	logger := slog.New(slog.NewTextHandler(&logBuf, nil))
	logger.Info("testing cred", "cred", cred)
	if !strings.Contains(logBuf.String(), "<redacted:api_key>") || strings.Contains(logBuf.String(), "sk-zeroize-canary-123456") {
		t.Fatalf("slog leaked or misformatted credential: %s", logBuf.String())
	}
	if _, err := json.Marshal(cred); err == nil {
		t.Fatal("expected MarshalJSON on ProviderCredential to fail")
	}
	_ = cred.Close()
	for i, b := range backingRef {
		if b != 0 {
			t.Fatalf("expected backing secret byte %d to be zeroed on Close(), got %d", i, b)
		}
	}
}

// 6. Safe header allowlist omits secret headers and renders non-ASCII as "<non-ascii>".
func reviewRegressionSafeHeaderAllowlist(t *testing.T) {
	hdrs := http.Header{
		"Authorization":        {"Bearer sk-secret"},
		"X-Api-Key":            {"sk-ant-secret"},
		"X-Goog-Api-Key":       {"AIza-secret"},
		"Api-Key":              {"az-secret"},
		"Cookie":               {"session=secret"},
		"Retry-After":          {"5"},
		"X-Request-Id":         {"req-123"},
		"X-Ratelimit-Reset":    {"10"},
		"Anthropic-Request-Id": {"non-ascii-\xff"},
	}
	safe := CaptureSafeHeaders(hdrs)
	if len(safe) != 4 {
		t.Fatalf("expected 4 safe headers, got %v", safe)
	}
	if safe["retry-after"] != "5" || safe["x-request-id"] != "req-123" ||
		safe["x-ratelimit-reset"] != "10" || safe["anthropic-request-id"] != "<non-ascii>" {
		t.Fatalf("unexpected safe headers: %v", safe)
	}
}

// 7. OpenAI Chat omits a ThinkingBlock on replay without a reasoning_field and fails closed on invalid block placements.
func reviewRegressionChatThinkingReplay(t *testing.T) {
	chatBody, err := buildChatBody(LlmRequest{
		Model: "qwen3-coder",
		Messages: []Message{
			UserMessage("Hi"),
			{Role: RoleAssistant, Content: []ContentBlock{
				ThinkingBlock{Text: "private chain of thought"},
				TextBlock{Text: "visible answer"},
			}},
			UserMessage("Thanks"),
		},
		MaxTokens: 32,
	}, false, chatDialectGenericCompat, nil, DefaultClientOptions())
	if err != nil {
		t.Fatalf("buildChatBody: %v", err)
	}
	replayed := chatBody["messages"].([]any)[1].(map[string]any)
	if want := map[string]any{"role": "assistant", "content": "visible answer"}; !reflect.DeepEqual(replayed, want) {
		t.Fatalf("OpenAI Chat without a reasoning_field must send no thinking: %v", replayed)
	}
	if _, err := buildChatBody(LlmRequest{
		Model: "qwen3-coder",
		Messages: []Message{
			{Role: RoleUser, Content: []ContentBlock{ToolUseBlock{ID: "1", Name: "f", Input: map[string]any{}}}},
		},
		MaxTokens: 32,
	}, false, chatDialectGenericCompat, nil, DefaultClientOptions()); err == nil {
		t.Fatal("expected error for tool_use in user message")
	}
}

// A raw map may carry one name in two spellings (http.Header.Add never does); they still combine, in a
// deterministic order, as the spec's duplicate rule says.
func TestCaptureSafeHeadersCombinesSpellings(t *testing.T) {
	got := CaptureSafeHeaders(http.Header{"X-Request-Id": {"a"}, "x-request-id": {"b"}})
	if want := map[string]string{"x-request-id": "a, b"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}

// A transport failure (nothing listens on the port) must not carry the request URL: its path holds the
// endpoint and, on list_models, a page token.
func TestTransportErrorDoesNotEchoTheRequestURL(t *testing.T) {
	provider, err := OpenAICompatible("http://127.0.0.1:1", "")
	if err != nil {
		t.Fatal(err)
	}
	defer provider.Close()
	_, err = chatOf(t, provider).Dispatch(context.Background(), LlmRequest{
		Model:     "m",
		Messages:  []Message{UserMessage("hi")},
		MaxTokens: 16,
	})
	if err == nil {
		t.Fatal("nothing listens on port 1")
	}
	text := fmt.Sprintf("%v %+v", err, err)
	if strings.Contains(text, "/v1/chat/completions") {
		t.Fatalf("error leaked the request URL: %s", text)
	}
}

// One name in two spellings combines before the value is judged: an unsafe first value makes the whole
// header "<non-ascii>", as in the other languages.
func TestCaptureSafeHeadersJudgesTheJoinedValue(t *testing.T) {
	got := CaptureSafeHeaders(http.Header{"X-Request-Id": {"café"}, "x-request-id": {"b"}})
	if want := map[string]string{"x-request-id": "<non-ascii>"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}
