# Executable conformance TCK (`tck/`)

`tck/` is the executable form of `spec/v0.3.md`, shared by every `descoped/llm-client` language implementation (Rust,
TypeScript, Python, Java, Go). Every language builds independently and MUST pass **100% of `tck/manifest.json`**.

## Architecture

### Layer 1: pure conformance vectors (`tck/vectors/*.json`)

Deterministic JSON vectors that run in-process with no network I/O:

| File | What it verifies |
|---|---|
| `profile-validation.json` | `ProviderProfile` normalization and all `ProfileError` variants |
| `credential-redaction.json` | `<redacted:kind>`, `auth_mode`, header-injection rejection, incompatible credential rejection |
| `model-routing.json` | Canonical and alias matching, explicit `serves` precedence, fail-closed ambiguity |
| `catalog-reconciliation.json` | `reconcile_catalog`: a provider's live model list compared with the caller's catalog |
| `json-forms.json` | JSON round trips of every request, response, chunk, `ModelSpec` and `ModelInfo`, and the serialized form of every error |
| `request-decoding.json` | Strict JSON decoding of `LlmRequest`, with rejection of unknown keys |
| `decisions.json` | `DecisionRequest` validation, and decoding of a response's probabilities, selected options and refusals |
| `safe-headers.json` | The allowlist of response headers that an event may contain, and the sanitization of their values |
| `sse-parser.json` | LF and CRLF framing, split chunks, multi-line `data:`, `:comment` keep-alives, EOF flush, rejection of lines above 32 MiB (also unterminated), 32 MiB event cap |
| `stream-aggregator.json` | The `StreamAggregator` state machine and all `AggregatorError` variants |
| `schema-dialect.json` | `validate_dialect`, OpenAI `is_strict_conformant`, `coerce_via_tool_use` / `extract_coerced_response` |
| `retry-policy.json` | Delay hints (`retry-after-ms`, `Retry-After` as delta-seconds and HTTP-date), the `429` reason per provider kind, and the decisions of the built-in policies with equal-jitter backoff |
| `limiter-aimd.json` | `AimdCore` sequences on a fixed clock: admission, additive increase, one multiplicative decrease per epoch, pauses and rejections |
| `cassette-digest.json` | RFC 8785 (JCS) canonical JSON and SHA-256 request digests |
| `client-tls.json` | Trust anchors and client certificates: supported PEM input, and rejection of invalid input before any network call |
| `response-helpers.json` | `LlmResponse` projections (`text`, `thinking`, `tool_uses`, verbatim `to_assistant_message`, strict `parse_json`) |
| `message-helpers.json` | `Message` tool-result constructors (`tool_result`, `tool_error`, and `tool_results`, which rejects an empty list) |

### Layer 2: loopback wire server (`tck/server/` and `tck/wire/*.json`)

One standalone Rust mock vendor server for HTTP/1.1 and SSE on loopback, scripted by `tck/wire/*.json`:

- `GET /__tck/health` → `200 {"ok":true,"scenarios":N}`
- `POST /__tck/session` with `{"scenario_id":"..."}` →
  `200 {"session_id":"...","base_url":"http://127.0.0.1:<port>/s/<session_id>"}`
- `POST /__tck/session/<session_id>/verify` → `200 {"ok":true,"exchanges_completed":N}` or
  `200 {"ok":false,"errors":[...]}`

The server serves a scenario with a `tls` field over TLS, with a certificate from `tck/tls` and an `https://`
`base_url`.

The client under test sets `ProviderProfile.base_url` to `<base_url>` (plus the optional `profile.base_url_suffix`) and
sends real HTTP requests for the operation in the scenario's `mode`.

The server verifies the HTTP method, path, query parameters, `required_headers`, `forbidden_headers`, and the exact JSON
`body` of each request. The self-test of the live smoke runners in `tck/smoke-selftest` uses the partial checks
`body_contains` and `body_absent_keys` instead of `body`. The server then replays scripted status codes,
`delay_headers_ms`, JSON or text bodies, and chunked `stream_chunks` with a `delay_ms` per chunk.

### Public names (`tck/verify_names.py`)

`python3 tck/verify_names.py` compares the tables of `docs/guide/names.md` with the public names in the sources of the
five languages, and the fields of the record types with each other. It fails when a language lacks a name or a field.

### Parity gate (`tck/verify_parity.py`)

Every language runner emits a `tck-report-<lang>.json` that conforms to
`spec/schemas/tck-manifest.schema.json#/$defs/TckReport`:

```json
{
  "spec_version": "0.3",
  "language": "rust",
  "passed": ["..."],
  "failed": [],
  "not_applicable": []
}
```

`python3 tck/verify_parity.py --manifest tck/manifest.json --repo-root .` checks that:

- every `spec/schemas/*.schema.json` declares Draft 2020-12 and an `$id`;
- the manifest and its files are consistent (matching IDs, no duplicates, no unregistered files);
- wire scenarios have the required structure, including preflight scenarios with no network traffic (`exchanges: []`);
- the cassette digests are correct;
- `tck/rules.json` maps every block of `spec/v0.3.md` to the cases or unit tests that cover its rules. The gate fails on
  a changed block, on a rule without coverage or a stated reason, and on a case that no rule references.

When `jsonschema` is installed, the script also validates `tck/manifest.json`, `tck/rules.json` and every
`tck/wire/*.json` file against their Draft 2020-12 schemas. Without the package it skips that step;
`--require-jsonschema`, which CI passes, makes a missing package an error.

`--reports <files...>` also requires **100% case ID coverage with zero failures** in every given report. A case that a
language cannot express (its types or HTTP library reject the input) is listed with its reason under `not_applicable` in
`tck/manifest.json`, and the language's report must list exactly the same cases.
