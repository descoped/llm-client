# Executable Conformance TCK (`tck/`)

`tck/` is the single source of behavioural truth shared across every `descoped/llm-client` language implementation
(Rust, TypeScript, Python, Java, Go). Every language builds independently and MUST pass **100% of `tck/manifest.json`**.

## Architecture

1. **Layer 1 — Pure Conformance Vectors (`tck/vectors/*.json`):**
   Deterministic JSON vectors executed directly in-process with no network I/O:
   - `profile-validation.json` — `ProviderProfile` normalization and all `ProfileError` variants
   - `credential-redaction.json` — `<redacted:kind>`, `auth_mode`, header-injection refusal, incompatible credential refusal
   - `model-routing.json` — canonical/alias matching, explicit `serves` precedence, strict fail-closed ambiguity
   - `catalog-reconciliation.json` — a platform's listed models compared with the caller's catalog
   - `json-forms.json` — the JSON form of every request, response, chunk, `ModelSpec` and `ModelInfo`, read and written back, and of every error, written
   - `request-decoding.json` — the strict JSON form of `LlmRequest`, unknown keys refused
   - `decisions.json` — the checks of a `DecisionRequest` and the reading of an answer's probabilities, picks and refusals
   - `safe-headers.json` — the response headers an event may carry, and how their values are cleaned
   - `sse-parser.json` — LF/CRLF framing, split chunks, multi-line `data:`, `:comment` keep-alives, EOF flush, `>32 MiB` line refusal (also unterminated), 32 MiB event cap
   - `stream-aggregator.json` — full `StreamAggregator` state machine and all 7 `AggregatorError` variants
   - `schema-dialect.json` — `validate_dialect`, OpenAI `is_strict_conformant`, `coerce_via_tool_use` / `extract_coerced_response`
   - `retry-policy.json` — delay hints (`retry-after-ms`, `Retry-After` delta-seconds and HTTP-date), the `429` reason per provider kind, and the shipped policies' decisions with equal-jitter backoff
   - `limiter-aimd.json` — `AimdCore` sequences on a fixed clock: admission, growth, one cut per epoch, pauses and refusals
   - `cassette-digest.json` — RFC 8785 (JCS) canonical JSON SHA-256 request digests
   - `client-tls.json` — trust anchors and client identities: what is accepted, and what is refused without a network call
   - `response-helpers.json` — `LlmResponse` projections (`text`, `thinking`, `tool_uses`, verbatim `to_assistant_message`, strict `parse_json`)
   - `message-helpers.json` — `Message` tool-result constructors (`tool_result`, `tool_error`, `tool_results` including empty refusal)

2. **Layer 2 — Shared Loopback Wire Server (`tck/server/` + `tck/wire/*.json`):**
   One standalone Rust loopback HTTP/1.1 + raw-TCP SSE mock vendor server driven directly by `tck/wire/*.json`:
   - `GET /__tck/health` → `200 {"ok":true,"scenarios":N}`
   - `POST /__tck/session` with `{"scenario_id":"..."}` → `200 {"session_id":"...","base_url":"http://127.0.0.1:<port>/s/<session_id>"}`
   - A scenario with a `tls` is served over TLS, with a certificate of `tck/tls`; its `base_url` is then an `https://` one
   - The client under test configures `ProviderProfile.base_url` to `<base_url>` (plus optional `profile.base_url_suffix`) and executes a real HTTP unary, streaming, or `list_models` call (including `wire/list-models.json` pagination, cycle/cap, Vertex refusal, `429` retry, and `302` refusal scenarios).
   - `tck/server` verifies the outbound HTTP method, path, query parameters, `required_headers`, `forbidden_headers`, and the exact JSON `body` (the live runners' self-test in `tck/smoke-selftest` uses the partial checks `body_contains` and `body_absent_keys` instead), and replays scripted status codes, `delay_headers_ms`, JSON/text bodies, and chunked `stream_chunks` with exact per-chunk `delay_ms`.
   - `POST /__tck/session/<session_id>/verify` → `200 {"ok":true,"exchanges_completed":N}` or `200 {"ok":false,"errors":[...]}`.

3. **100% Parity Gate (`tck/verify_parity.py`):**
   Every language runner emits a `tck-report-<lang>.json` conforming to `spec/schemas/tck-manifest.schema.json#/$defs/TckReport`:
   ```json
   {
     "spec_version": "0.3",
     "language": "rust",
     "passed": ["..."],
     "failed": [],
     "not_applicable": []
   }
   ```
   `tck/rules.json` maps every block of `spec/v0.3.md` to the cases or unit tests that hold its rules; the gate fails on a changed block, a rule nothing holds, and a case no rule asks for.

   `python3 tck/verify_parity.py --manifest tck/manifest.json --repo-root .` checks that every `spec/schemas/*.schema.json` declares Draft 2020-12 and an `$id`, that the manifest and its files are consistent (ids, counts, no orphans), that vector suites are well-formed, that wire scenarios have the required structure (including `exchanges: []` zero-network pre-flight scenarios), and the cassette digests. Installing `jsonschema` (or passing `--require-jsonschema`, as CI does) additionally validates `tck/manifest.json` and every `tck/wire/*.json` file against their Draft 2020-12 schemas; without it that step is skipped. Passing `--reports <files...>` additionally enforces **100% scenario ID coverage with zero failures** across every reported language. A case a language cannot express (its types or HTTP library refuse the input) is listed with its reason under `not_applicable` in `tck/manifest.json`; the report must list exactly the same cases.
