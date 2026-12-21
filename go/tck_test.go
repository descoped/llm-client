package llmclient

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strconv"
	"strings"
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

func runProfileVectors(t *testing.T, root string, passed, failed *[]string) {
	doc := loadJSONFile(t, filepath.Join(root, "tck", "vectors", "profile-validation.json"))
	cases, _ := jsonSlice(doc, "cases")
	for _, rawCase := range cases {
		c := rawCase.(map[string]any)
		id, _ := jsonString(c, "id")
		inputBytes, _ := marshalJSONNoEscape(c["input"])
		prof, err := ParseProviderProfileJSON(inputBytes)
		exp, _ := jsonMap(c, "expected")
		wantOK, _ := jsonBool(exp, "ok")

		ok := false
		if wantOK {
			if err != nil {
				t.Logf("%s: expected ok, got %v", id, err)
			} else {
				gotBytes, _ := json.Marshal(prof)
				gotMap, _ := decodeJSONMap(gotBytes)
				ok = canonicalEqual(gotMap, exp["normalized"])
				if !ok {
					t.Logf("%s: normalized mismatch\ngot: %s\nexp: %v", id, string(gotBytes), exp["normalized"])
				}
			}
		} else {
			if err == nil {
				t.Logf("%s: expected error, got ok %+v", id, prof)
			} else {
				var pe *ProfileError
				if errors.As(err, &pe) {
					wantKind, _ := jsonString(exp, "error_kind")
					kindOK := pe.KindStr() == wantKind
					fieldOK := true
					if wantField, hasField := jsonString(exp, "field"); hasField {
						fieldOK = (pe.Kind == ProfileErrUnknownField || pe.Kind == ProfileErrFieldNotHonoured) && pe.Field == wantField
					}
					ok = kindOK && fieldOK
					if !ok {
						t.Logf("%s: error mismatch: got %+v, exp %v", id, pe, exp)
					}
				}
			}
		}
		if ok {
			*passed = append(*passed, id)
		} else {
			*failed = append(*failed, id)
		}
	}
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
		exp, _ := jsonMap(c, "expected")
		credMap, _ := jsonMap(c, "credential")

		ok := false
		if pkStr, hasPK := jsonString(c, "provider_kind"); hasPK {
			kind := ProviderKind(pkStr)
			var cred *ProviderCredential
			var err error
			if credMap != nil {
				cred, err = parseTCKCredential(credMap)
			}
			if err != nil {
				t.Logf("%s: unexpected cred parse error: %v", id, err)
			} else {
				if cred != nil {
					defer cred.Close()
				}
				var baseURL *string
				if u, hasURL := jsonString(c, "base_url"); hasURL {
					baseURL = &u
				} else if kind == ProviderKindOpenAICompatible {
					u := "https://example.com"
					baseURL = &u
				}
				prof, perr := NewProviderProfile(ProviderProfileParams{
					ID:         "tck-cred-check",
					Kind:       kind,
					BaseURL:    baseURL,
					APIVersion: optJSONString(c, "api_version"),
					Deployment: optJSONString(c, "deployment"),
				})
				if perr != nil {
					t.Fatalf("%s: NewProviderProfile failed: %v", id, perr)
				}
				opts := DefaultClientOptions()
				if co, hasCO := jsonMap(c, "client_options"); hasCO {
					if v, ok := jsonString(co, "openrouter_referer"); ok {
						opts.OpenRouterReferer = &v
					}
					if v, ok := jsonString(co, "openrouter_title"); ok {
						opts.OpenRouterTitle = &v
					}
				}
				provider, cerr := CreateProvider(prof, cred, opts)
				wantOK, _ := jsonBool(exp, "ok")
				if cerr == nil {
					_ = provider.Close()
					ok = wantOK
				} else {
					var pe *LlmProviderError
					wantKind, _ := jsonString(exp, "error_kind")
					ok = !wantOK && errors.As(cerr, &pe) && pe.KindStr() == wantKind && refusalHidesSecret(cerr, exp)
				}
			}
		} else if wantOK, _ := jsonBool(exp, "ok"); wantOK {
			cred, err := parseTCKCredential(credMap)
			if err == nil {
				defer cred.Close()
				str := cred.String()
				goStr := cred.GoString()
				fmtV := fmt.Sprintf("%+v", cred)
				logVal := cred.LogValue().String()
				_, jsonErr := json.Marshal(cred)
				secret, _ := jsonString(exp, "must_not_contain")
				wantRedacted, _ := jsonString(exp, "redacted_string")
				wantMode, _ := jsonString(exp, "auth_mode")
				ok = string(cred.AuthMode()) == wantMode &&
					str == wantRedacted &&
					goStr == wantRedacted &&
					fmtV == wantRedacted &&
					logVal == wantRedacted &&
					jsonErr != nil &&
					!strings.Contains(str, secret) &&
					!strings.Contains(goStr, secret) &&
					!strings.Contains(fmtV, secret) &&
					!strings.Contains(logVal, secret)
			}
		} else {
			_, err := parseTCKCredential(credMap)
			var pe *LlmProviderError
			wantKind, _ := jsonString(exp, "error_kind")
			ok = errors.As(err, &pe) && pe.KindStr() == wantKind && refusalHidesSecret(err, exp)
		}

		if ok {
			*passed = append(*passed, id)
		} else {
			t.Logf("FAIL %s", id)
			*failed = append(*failed, id)
		}
	}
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
		model, _ := jsonString(c, "model")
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
		wantOK, _ := jsonBool(exp, "ok")

		ok := false
		if wantOK {
			switch operation {
			case "resolve_model_route":
				wantPID, hasPID := jsonString(exp, "profile_id")
				wantCM, hasCM := jsonString(exp, "canonical_model")
				ok = err == nil && hasPID && hasCM && res.ProfileID == wantPID && res.CanonicalModel == wantCM
			case "refuse_ambiguous_routes":
				_, hasPID := exp["profile_id"]
				ok = err == nil && !hasPID
			}
		} else {
			var re *ModelRouteError
			if errors.As(err, &re) {
				wantKind, _ := jsonString(exp, "error_kind")
				wantModel, _ := jsonString(exp, "model")
				if re.KindStr() == wantKind && re.Model == wantModel {
					switch re.Kind {
					case RouteErrNotInCatalog:
						ok = true
					case RouteErrNoConfiguredProvider:
						expProvs := toStringSlice(exp["providers"])
						ok = slices.Equal(re.Providers, expProvs)
					case RouteErrAmbiguousProvider:
						expProfs := toStringSlice(exp["profiles"])
						ok = slices.Equal(re.Profiles, expProfs)
					}
				}
			}
		}
		if ok {
			*passed = append(*passed, id)
		} else {
			t.Logf("FAIL %s", id)
			*failed = append(*failed, id)
		}
	}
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
		exp, _ := jsonMap(c, "expected")
		parser := NewSSEParser()

		wantOK, _ := jsonBool(exp, "ok")
		generated, isGenerated := jsonMap(c, "generated")
		var pushes [][]byte
		if isGenerated {
			input := generatedSSEInput(generated)
			for start := 0; start < len(input); start += sseGeneratedPushBytes {
				pushes = append(pushes, input[start:min(start+sseGeneratedPushBytes, len(input))])
			}
		} else {
			chunks, _ := jsonSlice(c, "chunks")
			for _, ch := range chunks {
				pushes = append(pushes, []byte(ch.(string)))
			}
			if raw, ok := c["push_bytes"].(json.Number); ok {
				size, err := raw.Int64()
				if err != nil {
					t.Fatalf("%s: push_bytes: %v", id, err)
				}
				pushes = slices.Collect(slices.Chunk(slices.Concat(pushes...), int(size)))
			}
		}
		var gotEvents []SSEEvent
		var parseErr error
		for _, push := range pushes {
			evs, err := parser.PushBytes(push)
			if err != nil {
				parseErr = err
				break
			}
			gotEvents = append(gotEvents, evs...)
		}
		// A generated case that expects an error must fail in a push, so Finish is not called.
		if parseErr == nil && (wantOK || !isGenerated) {
			rem, err := parser.Finish()
			if err != nil {
				parseErr = err
			} else {
				gotEvents = append(gotEvents, rem...)
			}
		}

		ok := false
		if wantLengths, hasLengths := jsonSlice(exp, "event_data_bytes"); wantOK && hasLengths {
			if parseErr == nil {
				got := make([]string, 0, len(gotEvents))
				for _, ev := range gotEvents {
					got = append(got, strconv.Itoa(len(ev.Data)))
				}
				want := make([]string, 0, len(wantLengths))
				for _, n := range wantLengths {
					want = append(want, n.(json.Number).String())
				}
				ok = reflect.DeepEqual(got, want)
			}
		} else if wantOK {
			if parseErr == nil {
				expRaw, _ := jsonSlice(exp, "events")
				expEvs := make([]SSEEvent, 0, len(expRaw))
				for _, re := range expRaw {
					em := re.(map[string]any)
					var evName *string
					if s, has := jsonString(em, "event"); has {
						cp := s
						evName = &cp
					}
					d, _ := jsonString(em, "data")
					expEvs = append(expEvs, SSEEvent{Event: evName, Data: d})
				}
				ok = reflect.DeepEqual(gotEvents, expEvs)
			}
		} else if parseErr != nil {
			pe := sseErrorToProviderError(parseErr)
			wantKind, _ := jsonString(exp, "error_kind")
			ok = pe.KindStr() == wantKind
		}

		if ok {
			*passed = append(*passed, id)
		} else {
			t.Logf("FAIL %s", id)
			*failed = append(*failed, id)
		}
	}
}

func runAggregatorVectors(t *testing.T, root string, passed, failed *[]string) {
	doc := loadJSONFile(t, filepath.Join(root, "tck", "vectors", "stream-aggregator.json"))
	cases, _ := jsonSlice(doc, "cases")
	for _, rawCase := range cases {
		c := rawCase.(map[string]any)
		id, _ := jsonString(c, "id")
		exp, _ := jsonMap(c, "expected")
		rawChunks, _ := jsonSlice(c, "chunks")

		agg := NewStreamAggregator()
		var aggErr error
		for _, rc := range rawChunks {
			b, _ := marshalJSONNoEscape(rc)
			chunk, err := UnmarshalStreamingChunk(b)
			if err != nil {
				t.Fatalf("%s: unmarshal chunk: %v", id, err)
			}
			if err := agg.Push(chunk); err != nil {
				aggErr = err
				break
			}
		}
		var resp *LlmResponse
		if aggErr == nil {
			resp, aggErr = agg.Finalize()
		}

		ok := false
		if wantOK, _ := jsonBool(exp, "ok"); wantOK {
			if aggErr != nil {
				t.Logf("%s: expected ok, got %v", id, aggErr)
			} else {
				expBytes, _ := marshalJSONNoEscape(exp["response"])
				var expResp LlmResponse
				if err := json.Unmarshal(expBytes, &expResp); err != nil {
					t.Fatalf("%s: parse expected response: %v", id, err)
				}
				ok = canonicalEqual(resp, expResp)
				if !ok {
					gotJSON, _ := json.MarshalIndent(resp, "", "  ")
					expJSON, _ := json.MarshalIndent(expResp, "", "  ")
					t.Logf("%s: mismatch\ngot: %s\nexp: %s", id, gotJSON, expJSON)
				}
			}
		} else {
			var ae *AggregatorError
			wantKind, _ := jsonString(exp, "error_kind")
			ok = errors.As(aggErr, &ae) && ae.KindStr() == wantKind
			if !ok {
				t.Logf("%s: expected error %q, got %v", id, wantKind, aggErr)
			}
		}

		if ok {
			*passed = append(*passed, id)
		} else {
			*failed = append(*failed, id)
		}
	}
}

func runSchemaVectors(t *testing.T, root string, passed, failed *[]string) {
	doc := loadJSONFile(t, filepath.Join(root, "tck", "vectors", "schema-dialect.json"))
	cases, _ := jsonSlice(doc, "cases")
	for _, rawCase := range cases {
		c := rawCase.(map[string]any)
		id, _ := jsonString(c, "id")
		exp, _ := jsonMap(c, "expected")
		op, _ := jsonString(c, "operation")

		ok := false
		switch op {
		case "validate_dialect":
			v := ValidateDialect(c["schema"])
			if wantOK, _ := jsonBool(exp, "ok"); wantOK {
				ok = v == nil
			} else if v != nil {
				if wantPath, hasPath := jsonString(exp, "path"); hasPath {
					ok = v.Path == wantPath
				} else {
					ok = true
				}
			}
		case "is_strict_conformant":
			wantStrict, _ := jsonBool(exp, "strict")
			ok = IsStrictConformant(c["schema"]) == wantStrict
		case "coerce_roundtrip":
			toolName, _ := jsonString(c, "tool_name")
			def, choice := CoerceViaToolUse(toolName, "coerce", c["schema"])
			respBytes, _ := marshalJSONNoEscape(c["response"])
			var resp LlmResponse
			if err := json.Unmarshal(respBytes, &resp); err != nil {
				t.Fatalf("%s: unmarshal response: %v", id, err)
			}
			extracted, err := ExtractCoercedResponse(&resp, toolName)
			tcTool, isTool := choice.(ToolChoiceTool)
			ok = def.Name == toolName && isTool && tcTool.Name == toolName
			var coercion *CoercionError
			if errors.As(err, &coercion) {
				want, _ := jsonMap(exp, "error")
				got := map[string]any{"kind": coercion.KindStr()}
				if coercion.Kind == CoercionErrToolNameMismatch {
					got["expected"], got["found"] = coercion.Expected, coercion.Found
				}
				ok = ok && want != nil && canonicalEqual(got, want)
			} else {
				ok = ok && err == nil && canonicalEqual(extracted, exp["extracted"])
			}
		default:
			t.Fatalf("unknown schema op %q", op)
		}

		if ok {
			*passed = append(*passed, id)
		} else {
			t.Logf("FAIL %s", id)
			*failed = append(*failed, id)
		}
	}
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
		ok := canon == expCanon && sha == expSha
		// An MCP server's token is never in the JSON form, so neither in the digest, and formatting
		// the request shows it redacted (spec §1.6).
		if secrets, has := jsonSlice(c, "must_not_contain"); has {
			forms := []struct{ name, text string }{
				{"JSON", string(marshaled)},
				{"canonical JSON", canon},
				{"%v", fmt.Sprintf("%v", req)},
				{"%+v", fmt.Sprintf("%+v", req)},
			}
			// A failure names the form and the secret's place in must_not_contain, never its text.
			for i, secret := range secrets {
				for _, form := range forms {
					if strings.Contains(form.text, secret.(string)) {
						t.Logf("FAIL %s: the %s form holds must_not_contain[%d]", id, form.name, i)
						ok = false
					}
				}
			}
			for _, form := range forms[2:] {
				if !strings.Contains(form.text, "<redacted:oauth_bearer>") {
					t.Logf("FAIL %s: %s shows no <redacted:oauth_bearer>", id, form.name)
					ok = false
				}
			}
		}
		closeMCPAuthorization(req)
		if ok {
			*passed = append(*passed, id)
		} else {
			t.Logf("FAIL %s\ncanon got: %s\ncanon exp: %s\nsha got: %s\nsha exp: %s", id, canon, expCanon, sha, expSha)
			*failed = append(*failed, id)
		}
	}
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
		default:
			t.Fatalf("%s: unknown type %q", id, requestType)
		}
		err := json.Unmarshal(reqBytes, req)
		exp, _ := jsonMap(c, "expected")
		wantOK, _ := jsonBool(exp, "ok")
		if (err == nil) == wantOK {
			*passed = append(*passed, id)
		} else {
			t.Logf("FAIL %s: unmarshal error %v", id, err)
			*failed = append(*failed, id)
		}
	}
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
		if err := runCassetteReplayCase(c); err != nil {
			t.Logf("FAIL %s: %v", id, err)
			*failed = append(*failed, id)
		} else {
			*passed = append(*passed, id)
		}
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
		return nil
	}
	if loadErr != nil {
		return fmt.Errorf("cassette refused: %w", loadErr)
	}
	kind, _ := jsonString(c, "provider_kind")
	replayer := NewReplayProvider(ProviderKind(kind), cassette)
	steps, _ := jsonSlice(c, "steps")
	for i, rawStep := range steps {
		step := rawStep.(map[string]any)
		op, _ := jsonString(step, "op")
		if op == "close" {
			if err := replayer.Close(); err != nil {
				return fmt.Errorf("step %d: close: %w", i, err)
			}
			continue
		}
		if op == "embedder" {
			var provider LlmProvider = replayer
			if _, has := provider.Embedder(); has == step["expected_absent"].(bool) {
				return fmt.Errorf("step %d: embedder there: %v, expected %v", i, has, step)
			}
			continue
		}
		ctx, cancel := context.WithCancel(context.Background())
		if cancelled, _ := step["cancelled"].(bool); cancelled {
			cancel()
		}
		var req LlmRequest
		if reqVal, hasReq := step["request"]; hasReq {
			reqBytes, _ := marshalJSONNoEscape(reqVal)
			if err := json.Unmarshal(reqBytes, &req); err != nil {
				cancel()
				return fmt.Errorf("step %d: unmarshal LlmRequest: %w", i, err)
			}
		}
		var resp *LlmResponse
		var callErr error
		switch op {
		case "dispatch":
			resp, callErr = replayer.Dispatch(ctx, req)
		case "dispatch_stream":
			var stream *ChunkStream
			stream, callErr = replayer.DispatchStream(ctx, req)
			if stream != nil {
				_ = stream.Close()
			}
		case "list_models":
			_, callErr = replayer.ListModels(ctx)
		default:
			callErr = fmt.Errorf("unknown op %q", op)
		}
		cancel()
		expResp, wantsResp := step["expected_response"]
		expErr, wantsErr := jsonMap(step, "expected_error")
		switch {
		case callErr != nil && wantsErr:
			if err := verifyExpectedProviderError(callErr, expErr); err != nil {
				return fmt.Errorf("step %d: %w", i, err)
			}
		case callErr != nil:
			return fmt.Errorf("step %d: failed with %v, expected %v", i, callErr, step)
		case !wantsResp || resp == nil:
			return fmt.Errorf("step %d: succeeded, expected %v", i, step)
		default:
			if err := sameJSON(resp, expResp); err != nil {
				return fmt.Errorf("step %d: response: %w", i, err)
			}
		}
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
	var gotVal, wantVal any
	if err := json.Unmarshal(gotBytes, &gotVal); err != nil {
		return err
	}
	if err := json.Unmarshal(wantBytes, &wantVal); err != nil {
		return err
	}
	if !reflect.DeepEqual(gotVal, wantVal) {
		return fmt.Errorf("got: %s\nexp: %s", gotBytes, wantBytes)
	}
	return nil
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
		respBytes, _ := marshalJSONNoEscape(c["response"])
		var resp LlmResponse
		if err := json.Unmarshal(respBytes, &resp); err != nil {
			t.Fatalf("%s: unmarshal LlmResponse: %v", id, err)
		}
		exp, _ := jsonMap(c, "expected")
		ok := true

		if expText, has := jsonString(exp, "text"); has {
			if resp.Text() != expText {
				t.Logf("%s: text mismatch: got %q, exp %q", id, resp.Text(), expText)
				ok = false
			}
		}
		if want, has := exp["container_id"]; has {
			var got any
			if id := resp.ContainerID(); id != nil {
				got = *id
			}
			if got != want {
				t.Logf("%s: container id mismatch: got %v, exp %v", id, got, want)
				ok = false
			}
		}
		if expThinking, has := jsonString(exp, "thinking"); has {
			if resp.Thinking() != expThinking {
				t.Logf("%s: thinking mismatch: got %q, exp %q", id, resp.Thinking(), expThinking)
				ok = false
			}
		}
		if expTools, has := exp["tool_uses"]; has && expTools != nil {
			actualTools := resp.ToolUses()
			actualBytes, err := json.Marshal(actualTools)
			if err != nil {
				t.Fatalf("%s: marshal ToolUses: %v", id, err)
			}
			var actualAny any
			dec := json.NewDecoder(bytes.NewReader(actualBytes))
			dec.UseNumber()
			if err := dec.Decode(&actualAny); err != nil {
				t.Fatalf("%s: decode ToolUses: %v", id, err)
			}
			if !canonicalEqual(actualAny, expTools) {
				t.Logf("%s: tool_uses mismatch\ngot: %s\nexp: %v", id, string(actualBytes), expTools)
				ok = false
			}
		}
		if expMsgVal, has := exp["assistant_message"]; has && expMsgVal != nil {
			expMsgBytes, _ := marshalJSONNoEscape(expMsgVal)
			var expMsg Message
			if err := json.Unmarshal(expMsgBytes, &expMsg); err != nil {
				t.Fatalf("%s: unmarshal expected assistant_message: %v", id, err)
			}
			gotMsg := resp.ToAssistantMessage()
			if !canonicalEqual(gotMsg, expMsg) {
				t.Logf("%s: assistant_message mismatch\ngot: %+v\nexp: %+v", id, gotMsg, expMsg)
				ok = false
			}
		}
		if pj, has := jsonMap(exp, "parse_json"); has {
			outcome, _ := jsonString(pj, "outcome")
			var decoded any
			err := resp.DecodeJSON(&decoded)
			switch outcome {
			case "ok":
				if err != nil || !canonicalEqual(decoded, pj["value"]) {
					t.Logf("%s: DecodeJSON mismatch: err=%v got=%v exp=%v", id, err, decoded, pj["value"])
					ok = false
				}
			case "error":
				wantKind, _ := jsonString(pj, "error_kind")
				var pe *LlmProviderError
				if !errors.As(err, &pe) || pe.KindStr() != wantKind {
					t.Logf("%s: DecodeJSON expected error %q, got %v", id, wantKind, err)
					ok = false
				}
			default:
				ok = false
			}
		}

		if ok {
			*passed = append(*passed, id)
		} else {
			*failed = append(*failed, id)
		}
	}
}

func runMessageHelperVectors(t *testing.T, root string, passed, failed *[]string) {
	doc := loadJSONFile(t, filepath.Join(root, "tck", "vectors", "message-helpers.json"))
	cases, _ := jsonSlice(doc, "cases")
	for _, rawCase := range cases {
		c := rawCase.(map[string]any)
		id, _ := jsonString(c, "id")
		op, _ := jsonString(c, "op")
		exp, _ := jsonMap(c, "expected")

		var gotMsg Message
		var gotErr error
		switch op {
		case "tool_result":
			tid, _ := jsonString(c, "tool_use_id")
			out, _ := jsonString(c, "output")
			gotMsg = ToolResultMessage(tid, out)
		case "tool_error":
			tid, _ := jsonString(c, "tool_use_id")
			out, _ := jsonString(c, "output")
			gotMsg = ToolErrorMessage(tid, out)
		case "tool_results":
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
			gotMsg, gotErr = ToolResultsMessage(blocks...)
		default:
			t.Fatalf("unknown message-helper op %q", op)
		}

		outcome, _ := jsonString(exp, "outcome")
		ok := false
		switch outcome {
		case "ok":
			if gotErr == nil {
				expMsgBytes, _ := marshalJSONNoEscape(exp["message"])
				var expMsg Message
				if err := json.Unmarshal(expMsgBytes, &expMsg); err != nil {
					t.Fatalf("%s: unmarshal expected message: %v", id, err)
				}
				ok = canonicalEqual(gotMsg, expMsg)
			}
		case "error":
			if gotErr != nil {
				if expErrObj, hasErr := jsonMap(exp, "error"); hasErr {
					expKind, _ := jsonString(expErrObj, "kind")
					var pe *LlmProviderError
					ok = errors.As(gotErr, &pe) && string(pe.Kind) == expKind
				} else {
					ok = true
				}
			}
		}

		if ok {
			*passed = append(*passed, id)
		} else {
			t.Logf("FAIL %s: msg=%+v err=%v", id, gotMsg, gotErr)
			*failed = append(*failed, id)
		}
	}
}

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
	for _, wf := range files {
		doc := loadJSONFile(t, wf)
		scenarios, _ := jsonSlice(doc, "scenarios")
		for _, rawSC := range scenarios {
			sc := rawSC.(map[string]any)
			id, _ := jsonString(sc, "id")
			if err := executeWireScenario(httpClient, serverURL, sc); err != nil {
				t.Logf("FAIL %s: %v", id, err)
				*failed = append(*failed, id)
			} else {
				*passed = append(*passed, id)
			}
		}
	}
}

func executeWireScenario(httpClient *http.Client, serverURL string, sc map[string]any) error {
	id, _ := jsonString(sc, "id")
	beginBody, _ := json.Marshal(map[string]string{"scenario_id": id})
	resp, err := httpClient.Post(serverURL+"/__tck/session", "application/json", bytes.NewReader(beginBody))
	if err != nil {
		return fmt.Errorf("begin session HTTP error: %w", err)
	}
	defer resp.Body.Close()
	var begin map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&begin); err != nil {
		return fmt.Errorf("begin session JSON error: %w", err)
	}
	sid, _ := jsonString(begin, "session_id")
	baseURL, _ := jsonString(begin, "base_url")
	if sid == "" || baseURL == "" {
		return fmt.Errorf("missing session_id/base_url in %v", begin)
	}

	profV, _ := jsonMap(sc, "profile")
	if suffix, ok := jsonString(profV, "base_url_suffix"); ok {
		baseURL += suffix
	}
	profID, _ := jsonString(profV, "id")
	kindStr, _ := jsonString(profV, "kind")
	var apiVer, dep *string
	if s, ok := jsonString(profV, "api_version"); ok {
		apiVer = &s
	}
	var reasoningField *ReasoningField
	if s, ok := jsonString(profV, "reasoning_field"); ok {
		f := ReasoningField(s)
		reasoningField = &f
	}
	if s, ok := jsonString(profV, "deployment"); ok {
		dep = &s
	}
	profile, err := NewProviderProfile(ProviderProfileParams{
		ID:             profID,
		Kind:           ProviderKind(kindStr),
		BaseURL:        &baseURL,
		APIVersion:     apiVer,
		Deployment:     dep,
		ReasoningField: reasoningField,
	})
	if err != nil {
		return fmt.Errorf("NewProviderProfile failed: %w", err)
	}

	var cred *ProviderCredential
	if credMap, ok := jsonMap(sc, "credential"); ok {
		c, err := parseTCKCredential(credMap)
		if err != nil {
			return fmt.Errorf("parseTCKCredential: %w", err)
		}
		cred = c
		defer cred.Close()
	}

	opts := DefaultClientOptions()
	if capsRaw, ok := jsonSlice(profV, "capabilities_override"); ok {
		set := NewCapabilitySet()
		for _, item := range capsRaw {
			if s, ok := item.(string); ok {
				set[ProviderCapability(s)] = struct{}{}
			}
		}
		opts.CapabilitiesOverride = set
	}

	var cancelAfterMs *uint64
	var parts retryParts
	if co, ok := jsonMap(sc, "client_options"); ok {
		if v, ok := jsonUint64(co, "unary_deadline_ms"); ok {
			opts.UnaryDeadline = time.Duration(v) * time.Millisecond
		}
		if v, ok := jsonUint64(co, "awaiting_response_ms"); ok {
			opts.AwaitingResponse = time.Duration(v) * time.Millisecond
		}
		if v, ok := jsonUint64(co, "stream_idle_ms"); ok {
			opts.StreamIdle = time.Duration(v) * time.Millisecond
		}
		var err error
		if parts, err = applyRetryOptions(co, &opts); err != nil {
			return err
		}
		if v, ok := jsonUint64(co, "cancel_after_ms"); ok {
			cp := v
			cancelAfterMs = &cp
		}
		if v, ok := jsonString(co, "openrouter_referer"); ok {
			opts.OpenRouterReferer = &v
		}
		if v, ok := jsonString(co, "openrouter_title"); ok {
			opts.OpenRouterTitle = &v
		}
		if v, exists := co["openrouter_provider_preferences"]; exists && v != nil {
			opts.OpenRouterProviderPreferences = v
		}
	}

	recorder := &recordingObserver{}
	if faulty, _ := sc["faulty_observer"].(bool); faulty {
		opts.Observer = panickingObserver{}
	} else if _, observed := exp0(sc)["observer"]; observed {
		opts.Observer = recorder
	}
	secret := ""
	if credMap, ok := jsonMap(sc, "credential"); ok {
		secret, _ = jsonString(credMap, "key")
	}

	provider, err := CreateProvider(profile, cred, opts)
	if err != nil {
		return fmt.Errorf("CreateProvider failed: %w", err)
	}
	if closer, ok := provider.(interface{ Close() error }); ok {
		defer closer.Close()
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if cancelAfterMs != nil {
		if *cancelAfterMs == 0 {
			cancel()
		} else {
			delay := time.Duration(*cancelAfterMs) * time.Millisecond
			time.AfterFunc(delay, cancel)
		}
	}
	// Taken before the provider is closed: closing must end it too.
	embedder, hasEmbedder := provider.Embedder()
	transcriber, hasTranscriber := provider.Transcriber()
	generator, hasGenerator := provider.ImageGenerator()
	speaker, hasSpeaker := provider.SpeechGenerator()
	// close_after_ms: the provider is closed that long after the call starts; 0 closes it now.
	if co, ok := jsonMap(sc, "client_options"); ok {
		if closeAfterMs, ok := jsonUint64(co, "close_after_ms"); ok {
			closeProvider := func() { _ = provider.(interface{ Close() error }).Close() }
			if closeAfterMs == 0 {
				closeProvider()
			} else {
				time.AfterFunc(time.Duration(closeAfterMs)*time.Millisecond, closeProvider)
			}
		}
	}
	// drop_after_ms: Go's native task cancellation is its context.
	if dropAfterMs, ok := jsonUint64(sc, "drop_after_ms"); ok {
		time.AfterFunc(time.Duration(dropAfterMs)*time.Millisecond, cancel)
	}

	mode, _ := jsonString(sc, "mode")
	exp, _ := jsonMap(sc, "expected")
	outcome, _ := jsonString(exp, "outcome")

	if mode == "embed" {
		if hasEmbedder == (outcome == "absent") {
			return fmt.Errorf("embedder there: %v, expected outcome %q", hasEmbedder, outcome)
		}
		if !hasEmbedder {
			return nil
		}
		var req EmbeddingRequest
		reqBytes, _ := marshalJSONNoEscape(sc["request"])
		if err := json.Unmarshal(reqBytes, &req); err != nil {
			return fmt.Errorf("unmarshal EmbeddingRequest: %w", err)
		}
		resp, embedErr := embedder.Embed(ctx, req)
		switch outcome {
		case "ok":
			if embedErr != nil {
				return fmt.Errorf("expected ok, got error: %v", embedErr)
			}
			if err := sameJSON(resp, exp["embedding_response"]); err != nil {
				return fmt.Errorf("embedding response: %w", err)
			}
		case "error":
			if embedErr == nil {
				return fmt.Errorf("expected error, got %+v", resp)
			}
			expErr, _ := jsonMap(exp, "error")
			if err := verifyExpectedProviderError(embedErr, expErr); err != nil {
				return err
			}
		default:
			return fmt.Errorf("unknown expected outcome %q", outcome)
		}
		if err := checkObserver(recorder, exp, secret); err != nil {
			return err
		}
		if err := parts.check(exp); err != nil {
			return err
		}
		return verifySession(httpClient, serverURL, sid)
	}

	if mode == "transcribe" {
		if hasTranscriber == (outcome == "absent") {
			return fmt.Errorf("transcriber there: %v, expected outcome %q", hasTranscriber, outcome)
		}
		if !hasTranscriber {
			return nil
		}
		var req TranscriptionRequest
		reqBytes, _ := marshalJSONNoEscape(sc["request"])
		if err := json.Unmarshal(reqBytes, &req); err != nil {
			return fmt.Errorf("unmarshal TranscriptionRequest: %w", err)
		}
		resp, transcribeErr := transcriber.Transcribe(ctx, req)
		switch outcome {
		case "ok":
			if transcribeErr != nil {
				return fmt.Errorf("expected ok, got error: %v", transcribeErr)
			}
			if err := sameJSON(resp, exp["transcription_response"]); err != nil {
				return fmt.Errorf("transcription response: %w", err)
			}
		case "error":
			if transcribeErr == nil {
				return fmt.Errorf("expected error, got %+v", resp)
			}
			expErr, _ := jsonMap(exp, "error")
			if err := verifyExpectedProviderError(transcribeErr, expErr); err != nil {
				return err
			}
		default:
			return fmt.Errorf("unknown expected outcome %q", outcome)
		}
		if err := checkObserver(recorder, exp, secret); err != nil {
			return err
		}
		if err := parts.check(exp); err != nil {
			return err
		}
		return verifySession(httpClient, serverURL, sid)
	}

	if mode == "generate_image" {
		if hasGenerator == (outcome == "absent") {
			return fmt.Errorf("image generator there: %v, expected outcome %q", hasGenerator, outcome)
		}
		if !hasGenerator {
			return nil
		}
		var req ImageRequest
		reqBytes, _ := marshalJSONNoEscape(sc["request"])
		if err := json.Unmarshal(reqBytes, &req); err != nil {
			return fmt.Errorf("unmarshal ImageRequest: %w", err)
		}
		resp, imageErr := generator.GenerateImage(ctx, req)
		switch outcome {
		case "ok":
			if imageErr != nil {
				return fmt.Errorf("expected ok, got error: %v", imageErr)
			}
			if err := sameJSON(resp, exp["image_response"]); err != nil {
				return fmt.Errorf("image response: %w", err)
			}
		case "error":
			if imageErr == nil {
				return fmt.Errorf("expected error, got %+v", resp)
			}
			expErr, _ := jsonMap(exp, "error")
			if err := verifyExpectedProviderError(imageErr, expErr); err != nil {
				return err
			}
		default:
			return fmt.Errorf("unknown expected outcome %q", outcome)
		}
		if err := checkObserver(recorder, exp, secret); err != nil {
			return err
		}
		if err := parts.check(exp); err != nil {
			return err
		}
		return verifySession(httpClient, serverURL, sid)
	}

	if mode == "generate_speech_stream" {
		if !hasSpeaker {
			return fmt.Errorf("no speech generator")
		}
		var req SpeechRequest
		reqBytes, _ := marshalJSONNoEscape(sc["request"])
		if err := json.Unmarshal(reqBytes, &req); err != nil {
			return fmt.Errorf("unmarshal SpeechRequest: %w", err)
		}
		abandonAfter, abandon := jsonUint64(sc, "abandon_after_chunks")
		var received []SpeechChunk
		abandoned := false
		stream, streamErr := speaker.GenerateSpeechStream(ctx, req)
		if streamErr == nil {
			for {
				if abandon && uint64(len(received)) >= abandonAfter {
					_ = stream.Close()
					abandoned = true
					break
				}
				chunk, more, err := stream.Next()
				if err != nil {
					streamErr = err
					break
				}
				if !more {
					break
				}
				received = append(received, chunk)
			}
		}
		// The pieces a reader gets from a body depend on the transport (spec §8.2): adjacent audio chunks of one
		// media type are joined.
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
		want := exp["speech_chunks"]
		if want == nil {
			want = []any{}
		}
		if err := sameJSON(joined, want); err != nil {
			return fmt.Errorf("speech chunks: %w", err)
		}
		if abandoned != (outcome == "abandoned") {
			return fmt.Errorf("expected outcome %q, abandoned: %v", outcome, abandoned)
		}
		switch outcome {
		case "abandoned":
		case "ok":
			if streamErr != nil {
				return fmt.Errorf("expected ok, got error: %v", streamErr)
			}
		case "error":
			if streamErr == nil {
				return fmt.Errorf("expected error, got a stream that ended well")
			}
			expErr, _ := jsonMap(exp, "error")
			if err := verifyExpectedProviderError(streamErr, expErr); err != nil {
				return err
			}
		default:
			return fmt.Errorf("unknown expected outcome %q", outcome)
		}
		if err := checkObserver(recorder, exp, secret); err != nil {
			return err
		}
		if err := parts.check(exp); err != nil {
			return err
		}
		return verifySession(httpClient, serverURL, sid)
	}

	if mode == "generate_speech" {
		if hasSpeaker == (outcome == "absent") {
			return fmt.Errorf("speech generator there: %v, expected outcome %q", hasSpeaker, outcome)
		}
		if !hasSpeaker {
			return nil
		}
		var req SpeechRequest
		reqBytes, _ := marshalJSONNoEscape(sc["request"])
		if err := json.Unmarshal(reqBytes, &req); err != nil {
			return fmt.Errorf("unmarshal SpeechRequest: %w", err)
		}
		resp, speechErr := speaker.GenerateSpeech(ctx, req)
		switch outcome {
		case "ok":
			if speechErr != nil {
				return fmt.Errorf("expected ok, got error: %v", speechErr)
			}
			if err := sameJSON(resp, exp["speech_response"]); err != nil {
				return fmt.Errorf("speech response: %w", err)
			}
		case "error":
			if speechErr == nil {
				return fmt.Errorf("expected error, got %+v", resp)
			}
			expErr, _ := jsonMap(exp, "error")
			if err := verifyExpectedProviderError(speechErr, expErr); err != nil {
				return err
			}
		default:
			return fmt.Errorf("unknown expected outcome %q", outcome)
		}
		if err := checkObserver(recorder, exp, secret); err != nil {
			return err
		}
		if err := parts.check(exp); err != nil {
			return err
		}
		return verifySession(httpClient, serverURL, sid)
	}

	if mode == "list_models" {
		models, listErr := provider.ListModels(ctx)
		switch outcome {
		case "ok":
			if listErr != nil {
				return fmt.Errorf("expected ok, got error: %v", listErr)
			}
			expModels, ok := jsonSlice(exp, "models")
			if !ok {
				return fmt.Errorf("expected.models must be an array")
			}
			if len(models) != len(expModels) {
				return fmt.Errorf("model count mismatch: got %d, exp %d", len(models), len(expModels))
			}
			for i, rawExp := range expModels {
				em := rawExp.(map[string]any)
				actual := models[i]
				expID, _ := jsonString(em, "id")
				if actual.ID != expID {
					return fmt.Errorf("models[%d].id mismatch: got %q, exp %q", i, actual.ID, expID)
				}
				var expDN *string
				if s, has := jsonString(em, "display_name"); has {
					cp := s
					expDN = &cp
				}
				if !equalOptString(actual.DisplayName, expDN) {
					return fmt.Errorf("models[%d].display_name mismatch: got %v, exp %v", i, actual.DisplayName, expDN)
				}
				var expCW *uint64
				if n, has := jsonUint64(em, "context_window"); has {
					cp := n
					expCW = &cp
				}
				if !equalOptUint64(actual.ContextWindow, expCW) {
					return fmt.Errorf("models[%d].context_window mismatch: got %v, exp %v", i, actual.ContextWindow, expCW)
				}
				var expMO *uint64
				if n, has := jsonUint64(em, "max_output"); has {
					cp := n
					expMO = &cp
				}
				if !equalOptUint64(actual.MaxOutput, expMO) {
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
			}
		case "error":
			if listErr == nil {
				return fmt.Errorf("expected error, got ok model list: %+v", models)
			}
			expErr, _ := jsonMap(exp, "error")
			if err := verifyExpectedProviderError(listErr, expErr); err != nil {
				return err
			}
		default:
			return fmt.Errorf("unknown expected outcome %q", outcome)
		}

		if err := checkObserver(recorder, exp, secret); err != nil {
			return err
		}
		if err := parts.check(exp); err != nil {
			return err
		}
		return verifySession(httpClient, serverURL, sid)
	}

	reqBytes, _ := marshalJSONNoEscape(sc["request"])
	var req LlmRequest
	if err := json.Unmarshal(reqBytes, &req); err != nil {
		return fmt.Errorf("parse LlmRequest: %w", err)
	}
	stopMCPTimers, err := setMCPAuthorization(req, sc["mcp_authorization"])
	if err != nil {
		return err
	}
	defer stopMCPTimers()

	received := []StreamingChunk{}
	abandoned := false
	var callResp *LlmResponse
	var callErr error

	switch mode {
	case "unary":
		callResp, callErr = provider.Dispatch(ctx, req)
	case "stream":
		stream, err := provider.DispatchStream(ctx, req)
		if err != nil {
			callErr = err
		} else if n, ok := jsonUint64(sc, "abandon_after_chunks"); ok {
			for i := uint64(0); i < n; i++ {
				chunk, more, err := stream.Next()
				if err != nil || !more {
					return fmt.Errorf("stream ended before %d chunks: %v", n, err)
				}
				received = append(received, chunk)
			}
			_ = stream.Close()
			abandoned = true
		} else {
			// pause_after_first_chunk_ms: the consumer stops pulling for that long after the first chunk.
			pauseMs, pause := jsonUint64(sc, "pause_after_first_chunk_ms")
			callResp, callErr = CollectStream(stream, func(chunk StreamingChunk) {
				received = append(received, chunk)
				if pause && len(received) == 1 {
					time.Sleep(time.Duration(pauseMs) * time.Millisecond)
				}
			})
		}
	default:
		return fmt.Errorf("unknown mode %q", mode)
	}

	// Exactly the chunks the caller received, before an error too; a case without any says so by
	// leaving `expected.chunks` out.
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
	if abandoned != (outcome == "abandoned") {
		return fmt.Errorf("expected outcome %q, abandoned: %v", outcome, abandoned)
	}
	switch outcome {
	case "abandoned":
	case "ok":
		if callErr != nil {
			return fmt.Errorf("expected ok, got error: %v", callErr)
		}
		expRespBytes, _ := marshalJSONNoEscape(exp["response"])
		var expResp LlmResponse
		if err := json.Unmarshal(expRespBytes, &expResp); err != nil {
			return fmt.Errorf("parse expected response: %w", err)
		}
		if !canonicalEqual(callResp, expResp) {
			gotPretty, _ := json.MarshalIndent(callResp, "", "  ")
			expPretty, _ := json.MarshalIndent(expResp, "", "  ")
			return fmt.Errorf("response mismatch\ngot: %s\nexp: %s", gotPretty, expPretty)
		}
	case "error":
		if callErr == nil {
			return fmt.Errorf("expected error, got ok response: %+v", callResp)
		}
		expErr, _ := jsonMap(exp, "error")
		if err := verifyExpectedProviderError(callErr, expErr); err != nil {
			return err
		}
	default:
		return fmt.Errorf("unknown expected outcome %q", outcome)
	}

	if err := checkObserver(recorder, exp, secret); err != nil {
		return err
	}
	if err := parts.check(exp); err != nil {
		return err
	}

	// Verify server-side outbound wire expectations (headers, query, body, exchange count).
	return verifySession(httpClient, serverURL, sid)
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
		if headersDiffer || !isSubset(expAttempt, got) {
			return fmt.Errorf("observer: attempt[%d] mismatch\ngot: %v\nexp: %v", i, got, expAttempt)
		}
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
	if expCall, ok := obs["call_end"]; ok && !isSubset(expCall, call) {
		return fmt.Errorf("observer: call_end mismatch\ngot: %v\nexp: %v", call, expCall)
	}
	if secret != "" {
		all, _ := json.Marshal([]any{attempts, calls})
		if strings.Contains(string(all), secret) {
			return fmt.Errorf("observer: an event carries the credential")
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
		if wantCap, ok := jsonString(expErr, "capability"); ok && string(pe.Capability) != wantCap {
			return fmt.Errorf("capability mismatch: got %q, exp %q", pe.Capability, wantCap)
		}
	case ErrKindContextExceeded:
		if wantModel, ok := jsonString(expErr, "model"); ok && pe.Model != wantModel {
			return fmt.Errorf("model mismatch: got %q, exp %q", pe.Model, wantModel)
		}
	case ErrKindTransient, ErrKindStatus:
		if wantStatus, ok := jsonUint64(expErr, "status"); ok && uint64(pe.Status) != wantStatus {
			return fmt.Errorf("status mismatch: got %d, exp %d", pe.Status, wantStatus)
		}
		if wantDetail, ok := jsonString(expErr, "detail"); ok && pe.Kind == ErrKindTransient && pe.Message != wantDetail {
			return fmt.Errorf("detail mismatch: got %q, exp %q", pe.Message, wantDetail)
		}
		if wantMessage, ok := jsonString(expErr, "message"); ok && pe.Kind == ErrKindStatus && pe.Message != wantMessage {
			return fmt.Errorf("message mismatch: got %q, exp %q", pe.Message, wantMessage)
		}
	case ErrKindFiltered:
		if err := sameJSON(pe.Reason, expErr["reason"]); err != nil {
			return fmt.Errorf("reason: %w", err)
		}
	case ErrKindUpstreamTimeout:
		if wantPhase, ok := jsonString(expErr, "phase"); ok && string(pe.Phase) != wantPhase {
			return fmt.Errorf("phase mismatch: got %q, exp %q", pe.Phase, wantPhase)
		}
	case ErrKindRateLimited:
		if wantReason, ok := jsonString(expErr, "reason"); ok && string(pe.RateLimitReason) != wantReason {
			return fmt.Errorf("reason mismatch: got %q, exp %q", pe.RateLimitReason, wantReason)
		}
		if wantSec, ok := jsonUint64(expErr, "retry_after_seconds"); ok {
			if pe.RetryAfterSeconds == nil || *pe.RetryAfterSeconds != wantSec {
				return fmt.Errorf("retry_after_seconds mismatch: got %v, exp %d", pe.RetryAfterSeconds, wantSec)
			}
		}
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
	runCassetteReplayVectors(t, root, &passed, &failed)
	runResponseHelperVectors(t, root, &passed, &failed)
	runMessageHelperVectors(t, root, &passed, &failed)
	runWireSuites(t, root, serverURL, &passed, &failed)

	report := map[string]any{
		"spec_version":   "0.1",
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

	liveResp, err := recorder.Dispatch(context.Background(), req)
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
	replayResp, err := replayer.Dispatch(context.Background(), req)
	if err != nil {
		t.Fatalf("replay dispatch: %v", err)
	}
	if !canonicalEqual(liveResp, replayResp) {
		t.Fatalf("replay mismatch:\nlive:   %+v\nreplay: %+v", liveResp, replayResp)
	}
	// Replay itself (FIFO, the miss, the refusals) is pinned by the cassette replay vectors.
}

func TestClosedVocabularyExhaustiveCanaries(t *testing.T) {
	for _, k := range AllProviderKinds() {
		switch k {
		case ProviderKindOpenAI, ProviderKindOpenAICompatible, ProviderKindGemini, ProviderKindAnthropic, ProviderKindOpenRouter:
		default:
			t.Fatalf("unhandled ProviderKind: %v", k)
		}
	}
	for _, p := range AllUpstreamTimeoutPhases() {
		switch p {
		case TimeoutPhaseRequestDeadline, TimeoutPhaseAwaitingResponse, TimeoutPhaseStreamIdle:
		default:
			t.Fatalf("unhandled UpstreamTimeoutPhase: %v", p)
		}
	}
	for _, m := range AllProviderAuthModes() {
		switch m {
		case AuthModeUnspecified, AuthModeAPIKey, AuthModeOAuthBearer, AuthModeGCPADC:
		default:
			t.Fatalf("unhandled ProviderAuthMode: %v", m)
		}
	}
	for _, r := range AllRoles() {
		switch r {
		case RoleSystem, RoleUser, RoleAssistant:
		default:
			t.Fatalf("unhandled Role: %v", r)
		}
	}
	for _, e := range AllReasoningEfforts() {
		switch e {
		case ReasoningNone, ReasoningMinimal, ReasoningLow, ReasoningMedium, ReasoningHigh, ReasoningXhigh, ReasoningMax:
		default:
			t.Fatalf("unhandled ReasoningEffort: %v", e)
		}
	}
	for _, e := range AllComputerEnvironments() {
		switch e {
		case ComputerEnvironmentBrowser, ComputerEnvironmentMobile, ComputerEnvironmentDesktop:
		default:
			t.Fatalf("unhandled ComputerEnvironment: %v", e)
		}
	}
	for _, f := range AllReasoningFields() {
		switch f {
		case ReasoningFieldReasoningContent, ReasoningFieldReasoning:
		default:
			t.Fatalf("unhandled ReasoningField: %v", f)
		}
	}
	for _, c := range AllProviderCapabilities() {
		switch c {
		case CapabilityBasicCompletion, CapabilityStreaming, CapabilityToolUse, CapabilityStructuredOutputs, CapabilityMultiTurnReasoning, CapabilityPromptCaching,
			CapabilityWebSearch, CapabilityWebFetch, CapabilityCodeExecution, CapabilityFileSearch, CapabilityMCP, CapabilityToolSearch, CapabilityComputerUse:
		default:
			t.Fatalf("unhandled ProviderCapability: %v", c)
		}
	}
	for _, r := range AllRateLimitReasons() {
		switch r {
		case RateLimitReasonRate, RateLimitReasonQuota, RateLimitReasonLimiter:
		default:
			t.Fatalf("unhandled RateLimitReason: %v", r)
		}
	}
	for _, k := range AllAimdKeys() {
		switch k {
		case AimdKeyProviderModel, AimdKeyProvider:
		default:
			t.Fatalf("unhandled AimdKey: %v", k)
		}
	}
	for _, src := range AllRetrySources() {
		switch src {
		case RetrySourceRetryAfter, RetrySourceBackoff:
		default:
			t.Fatalf("unhandled RetrySource: %v", src)
		}
	}
	decisions := []RetryDecision{RetryDecisionStop{}, RetryDecisionRetry{}}
	for _, d := range decisions {
		switch d.(type) {
		case RetryDecisionStop, RetryDecisionRetry:
		default:
			t.Fatalf("unhandled RetryDecision: %T", d)
		}
	}
	admissions := []Admission{AdmissionAdmitted{}, AdmissionQueued{}, AdmissionRefused{}}
	for _, a := range admissions {
		switch a.(type) {
		case AdmissionAdmitted, AdmissionQueued, AdmissionRefused:
		default:
			t.Fatalf("unhandled Admission: %T", a)
		}
	}
	for _, ek := range AllLlmProviderErrorKinds() {
		switch ek {
		case ErrKindCancelled, ErrKindConfiguration, ErrKindCapabilityUnsupported, ErrKindContextExceeded,
			ErrKindFiltered, ErrKindRateLimited, ErrKindTransient, ErrKindUpstreamTimeout,
			ErrKindStatus, ErrKindParse, ErrKindHTTP, ErrKindInternal:
		default:
			t.Fatalf("unhandled LlmProviderErrorKind: %v", ek)
		}
	}
	for _, pk := range AllProfileErrorKinds() {
		switch pk {
		case ProfileErrUnknownField, ProfileErrInvalidID,
			ProfileErrMissingBaseURL, ProfileErrInvalidBaseURL,
			ProfileErrInsecureBaseURL, ProfileErrInvalidAzureConfig, ProfileErrFieldNotHonoured:
		default:
			t.Fatalf("unhandled ProfileErrorKind: %v", pk)
		}
	}
	for _, rk := range AllModelRouteErrorKinds() {
		switch rk {
		case RouteErrNotInCatalog, RouteErrNoConfiguredProvider, RouteErrAmbiguousProvider:
		default:
			t.Fatalf("unhandled ModelRouteErrorKind: %v", rk)
		}
	}
	for _, ak := range AllAggregatorErrorKinds() {
		switch ak {
		case AggErrOverlappingToolUseStart, AggErrUnstartedToolUseDelta, AggErrUnstartedToolUseSignature,
			AggErrUnstartedToolUseStop, AggErrInvalidToolArgs, AggErrMissingFinishReason, AggErrUnterminatedToolUse:
		default:
			t.Fatalf("unhandled AggregatorErrorKind: %v", ak)
		}
	}

	safety := []SafetyCategory{
		SafetyCategorySafety{},
		SafetyCategoryRecitation{},
		SafetyCategoryBlocklist{},
		SafetyCategoryProhibitedContent{},
		SafetyCategorySensitivePII{},
		SafetyCategoryMalformedToolCall{},
		SafetyCategoryCyber{},
		SafetyCategoryBio{},
		SafetyCategoryFrontierLLM{},
		SafetyCategoryGeneralHarms{},
		SafetyCategoryOther{Reason: "x"},
	}
	for _, s := range safety {
		switch s.(type) {
		case SafetyCategorySafety, SafetyCategoryRecitation, SafetyCategoryBlocklist,
			SafetyCategoryProhibitedContent, SafetyCategorySensitivePII, SafetyCategoryMalformedToolCall,
			SafetyCategoryCyber, SafetyCategoryBio, SafetyCategoryFrontierLLM,
			SafetyCategoryGeneralHarms, SafetyCategoryOther:
		default:
			t.Fatalf("unhandled SafetyCategory: %T", s)
		}
	}

	finishReasons := []FinishReason{
		FinishReasonEndTurn{},
		FinishReasonMaxTokens{},
		FinishReasonStopSequence{},
		FinishReasonToolUse{},
		FinishReasonPaused{},
		FinishReasonFiltered{Reason: SafetyCategorySafety{}},
	}
	for _, fr := range finishReasons {
		switch fr.(type) {
		case FinishReasonEndTurn, FinishReasonMaxTokens, FinishReasonStopSequence,
			FinishReasonToolUse, FinishReasonPaused, FinishReasonFiltered:
		default:
			t.Fatalf("unhandled FinishReason: %T", fr)
		}
	}

	rfs := []ResponseFormat{
		ResponseFormatAuto{},
		ResponseFormatJSONSchema{Name: "n", Schema: map[string]any{}},
	}
	for _, r := range rfs {
		switch r.(type) {
		case ResponseFormatAuto, ResponseFormatJSONSchema:
		default:
			t.Fatalf("unhandled ResponseFormat: %T", r)
		}
	}

	tcs := []ToolChoice{
		ToolChoiceAuto{},
		ToolChoiceNone{},
		ToolChoiceRequired{},
		ToolChoiceTool{Name: "f"},
	}
	for _, tc := range tcs {
		switch tc.(type) {
		case ToolChoiceAuto, ToolChoiceNone, ToolChoiceRequired, ToolChoiceTool:
		default:
			t.Fatalf("unhandled ToolChoice: %T", tc)
		}
	}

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
	for _, b := range blocks {
		switch b.(type) {
		case TextBlock, ImageBlock, DocumentBlock, ToolUseBlock, ToolResultBlock, ThinkingBlock, RedactedThinkingBlock, ProviderToolBlock:
		default:
			t.Fatalf("unhandled ContentBlock: %T", b)
		}
	}

	providerTools := []ProviderTool{WebSearchTool{}, WebFetchTool{}, CodeExecutionTool{}, FileSearchTool{}, MCPTool{}, ToolSearchTool{}}
	for _, tool := range providerTools {
		switch tool.(type) {
		case WebSearchTool, WebFetchTool, CodeExecutionTool, FileSearchTool, MCPTool, ToolSearchTool:
		default:
			t.Fatalf("unhandled ProviderTool: %T", tool)
		}
	}

	sources := []MediaSource{
		Base64Source{MediaType: "image/png", Data: "iVBORw=="},
		URLSource{URL: "https://example.com/a.png"},
	}
	for _, s := range sources {
		switch s.(type) {
		case Base64Source, URLSource:
		default:
			t.Fatalf("unhandled MediaSource: %T", s)
		}
	}

	chunks := []StreamingChunk{
		TextDeltaChunk{Text: "a"},
		TextStopChunk{},
		CitationChunk{Citation: Citation{URL: new("https://example.com")}},
		ProviderToolChunk{Provider: ProviderKindOpenAI, Data: map[string]any{}},
		ThinkingDeltaChunk{Text: "t"},
		ThinkingSignatureChunk{Signature: "s"},
		ThinkingEncryptedChunk{Encrypted: "e"},
		RedactedThinkingChunk{Data: "d"},
		ToolUseStartChunk{ID: "1", Name: "f"},
		ToolUseDeltaChunk{PartialArgs: "{}"},
		ToolUseSignatureChunk{Signature: "s"},
		ToolUseStopChunk{},
		MessageDeltaChunk{FinishReason: FinishReasonEndTurn{}},
		ModelIDChunk{Model: "m"},
		UpstreamRouteChunk{Route: UpstreamRoute{}},
	}
	for _, ch := range chunks {
		switch ch.(type) {
		case TextDeltaChunk, TextStopChunk, CitationChunk, ProviderToolChunk,
			ThinkingDeltaChunk, ThinkingSignatureChunk, ThinkingEncryptedChunk,
			RedactedThinkingChunk, ToolUseStartChunk, ToolUseDeltaChunk, ToolUseSignatureChunk,
			ToolUseStopChunk, MessageDeltaChunk, ModelIDChunk, UpstreamRouteChunk:
		default:
			t.Fatalf("unhandled StreamingChunk: %T", ch)
		}
	}

	for _, ch := range []SpeechChunk{SpeechAudioChunk{Data: []byte{1}, MediaType: "audio/pcm"}, SpeechEndChunk{}} {
		switch ch.(type) {
		case SpeechAudioChunk, SpeechEndChunk:
		default:
			t.Fatalf("unhandled SpeechChunk: %T", ch)
		}
	}

	operations := []Operation{OperationDispatch, OperationDispatchStream, OperationListModels, OperationEmbed,
		OperationTranscribe, OperationGenerateImage, OperationGenerateSpeech, OperationGenerateSpeechStream}
	for _, op := range operations {
		switch op {
		case OperationDispatch, OperationDispatchStream, OperationListModels, OperationEmbed, OperationTranscribe,
			OperationGenerateImage, OperationGenerateSpeech, OperationGenerateSpeechStream:
		default:
			t.Fatalf("unhandled Operation: %v", op)
		}
	}
}

func TestReviewRegressionsFailClosed(t *testing.T) {
	// 1. Unknown fields on core request/sampling structs must fail closed.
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

	// Unknown field on LlmRequest itself.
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
		"capabilities": ["basic_completion"],
		"rogue": 1
	}`), &spec)
	if err == nil || !strings.Contains(err.Error(), "unknown field") {
		t.Fatalf("expected unknown field error on ModelSpec, got: %v", err)
	}

	// 2. Hostile Vertex project/location values must be rejected in NewGCPADCCredential.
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

	// 3. An SSE line of exactly the cap ending with CRLF must succeed; one byte more must fail.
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

	// 4. Conflicting canonical_model aliases on the same profile must fail closed as AmbiguousProvider.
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
			"capabilities": ["basic_completion"]
		},
		{
			"id": "m-two",
			"aliases": ["shared"],
			"provider": "openai",
			"display_name": "Two",
			"context_window": 128000,
			"max_output": 4096,
			"capabilities": ["basic_completion"]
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

	// 5. Credential redaction in slog, MarshalJSON refusal, and Close() zeroing backing bytes.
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

	// 6. Safe header allowlist omits secret headers and renders non-ASCII as "<non-ascii>".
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

	// 7. OpenAI Chat omits a ThinkingBlock on replay without a reasoning_field and fails closed on invalid block placements.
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
	_, err = provider.Dispatch(context.Background(), LlmRequest{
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
