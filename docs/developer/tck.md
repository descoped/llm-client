---
title: Conformance suite
description: Layer 1 JSON vectors, Layer 2 loopback wire scenarios, and the cross-language parity gate.
order: 3
---

# Conformance suite

The shared [TCK](../glossary.md#tck) under `tck/` encodes the [specification](specification.md) as executable tests.
Rust, TypeScript, Python, Java, and Go run identical fixtures and must pass every case listed in `tck/manifest.json`.

![Architecture of the shared conformance suite](images/tck-architecture.svg)

## Layer 1 pure JSON vectors

Files under `tck/vectors/` hold deterministic test cases executed in-process by each language with no network I/O.

| File | What it verifies |
| --- | --- |
| `cassette-digest.json` | RFC 8785 (JCS) canonical JSON serialization, UTF-16 key sorting, SHA-256 request digests, `ReplayProvider` replay, and strict cassette loading. |
| `catalog-reconciliation.json` | `reconcile_catalog` diffing against live model lists, code-point sorting, deduplication, and alias exclusion. |
| `decisions.json` | `check_decision_request` (every request rule, against varied capabilities) and `parse_decision` (answer projection, absent fields, `vendor`, and every `parse` rule). |
| `credential-redaction.json` | `<redacted:kind>` formatting, `auth_mode`, header-injection refusal, incompatible or absent credentials, and OpenRouter header checks. |
| `message-helpers.json` | `tool_result`, `tool_error`, and `tool_results` user-message builders, including refusal of empty tool-result lists. |
| `model-routing.json` | `resolve_model_route` canonical and alias matching, explicit `serves` precedence, fail-closed ambiguity errors, and the `refuse_ambiguous_routes` startup check (`operation` field). |
| `profile-validation.json` | `ProviderProfile` normalization, loopback `http://` rules, Azure field pairing, and `ProfileError` rejections. |
| `client-tls.json` | `trust_anchors_pem` and `ClientIdentity`: accepted certificates and key forms, refused text, keys and base URLs, and redaction. |
| `json-forms.json` | The JSON form of every request, response, chunk, `ModelSpec` and `ModelInfo`: each value is read, written, and read again to an equal one. Also the values a reader refuses, and the written form of every error. |
| `request-decoding.json` | Strict JSON decoding of `LlmRequest`: unknown keys on `tool_choice`, `response_format`, media source, and provider-tool variants (including unit variants) and non-boolean `strict` values are rejected. |
| `response-helpers.json` | `text`, `thinking`, `tool_uses`, verbatim `to_assistant_message` signature preservation, and strict `parse_json`. |
| `limiter-aimd.json` | `AimdParams` validation and deterministic `AimdCore` sequences on a fixed clock: admission, queueing, additive growth on success, one cut per overload epoch, hinted pauses, queue-wait refusals, withdrawal, and key ordering. |
| `retry-policy.json` | Built-in policy construction and `decide` (budgets, equal-jitter backoff with a fixed `random`, long hints, `max_elapsed`), `retry-after-ms` and `Retry-After` delay hints, and per-provider `429` reason classification. |
| `safe-headers.json` | `capture_safe_headers` allowlist matching, secret omission, duplicate value joining, and `<non-ascii>` rendering. |
| `schema-dialect.json` | `validate_dialect` (what each kind of schema node may hold, and the JSON pointer of each violation), OpenAI `is_strict_conformant`, and `coerce_via_tool_use` / `extract_coerced_response` round-trips. |
| `sse-parser.json` | LF and CRLF framing, split chunks and UTF-8 characters, multi-line `data:`, comments, BOM handling, EOF flush, `>32 MiB` line refusal (including unterminated lines), and the 32 MiB event cap. |
| `stream-aggregator.json` | `StreamAggregator` state machine, split deltas, signed thinking, tool-use promotion, and `AggregatorError` variants. |

## Layer 2 wire scenarios and loopback server

Files under `tck/wire/` script real HTTP and SSE exchanges against the standalone Rust loopback server in `tck/server/`.

| File | What it verifies |
| --- | --- |
| `anthropic.json` | Messages API unary and SSE calls, API-key and OAuth-bearer auth, three-bucket usage, adaptive reasoning, signed thinking, mid-stream errors, spend-limit `429`s, and no retry after a `2xx` head. |
| `embeddings.json` | `embed` across supporting kinds: request serialization, float and base64 vector decoding, index ordering, rejected or incomplete responses, oversized inputs, preflight errors, retries, observer events, and unsupported kinds. |
| `transport.json` | Connections over TLS: trust anchors, client certificates, refused servers and names; and `trace_context` on every operation, retry and page, with invalid values and a failing callback. |
| `transcription.json` | `transcribe` across supporting kinds: multipart and JSON requests, text, language, word timestamps, speaker diarization, usage, incomplete responses, preflight errors, audio payload replay on retry, observer events, and unsupported kinds. |
| `images.json` | `generate_image` across supporting kinds: text-to-image generation and image editing, all request fields, explicit and magic-byte media types, omitted drafts, refused prompts, empty image responses, preflight errors, observer events, and unsupported kinds. |
| `speech.json` | `generate_speech` across supporting kinds: full request fields, raw audio bodies and media-type resolution (explicit, absent, or mismatched), Gemini audio parts, empty or truncated responses, preflight errors, and unsupported kinds; `generate_speech_stream`: streamed audio chunks, Gemini SSE framing, pre-head retries, truncated or idle streams, and early abandonment. |
| `decisions.json` | `decide` on `system_one`: every question type, JSON state, definitions, refusals, API-key, OAuth-bearer and keyless auth, provider options, the error shapes of TypeSafe, Ollama, llama.cpp and vLLM, `context_exceeded`, `429` retry, absent call interfaces, and `list_models`; on `openrouter`: its route, headers and preferences, `upstream_route`, and its error envelope; on `openai`: the `/v1/decisions` body, answers by name, states of text, JSON, and image parts, refusals, and its errors. |
| `gemini.json` | `generateContent` unary and `?alt=sse` streaming, `thoughtSignature` echo, tool-name recovery, safety filtering, encoded path segments, and `ResilientRetry` backoff on a `503`. |
| `list-models.json` | `list_models` across every adapter, pagination, Vertex refusal, `429` retry, `302` refusal, and pagination cycle or page-cap errors. |
| `openai-chat.json` | Chat Completions over loopback and Azure deployment URLs, streaming usage, tool-name deduplication, refusal parity, body size caps, and Azure's `retry-after-ms`. |
| `openai-responses.json` | Responses API unary and SSE calls, `429` retry and exhaustion, built-in and scripted retry policies, quota `429`s, recording and AIMD limiters, timeouts, keep-alives, cancellation, broken connections, `302` refusal, observer events, and stream abandonment. |
| `openrouter.json` | Attribution headers, provider preferences, `upstream_route` cost and receipt projection, spent credit and the in-flight budget of a `402`, and `502` transient errors. |
| `preflight.json` | Zero-network (`exchanges: []`) preflight refusals for cancellation, empty models, `min_output_tokens`, blank and duplicate tool names, sampling fields the API does not have, reasoning `none` and `strict` tools on Gemini, images and documents, provider tools, computer use, later `system` messages, closed providers, capabilities, and validation order. |

Each language runner starts `llm-client-tck-server --wire-dir tck/wire --port 0`, reads `TCK_SERVER_URL` from stdout,
and runs every scenario in an isolated HTTP session:

1. The runner calls `POST /__tck/session` with `{"scenario_id": "..."}` and receives a `session_id` and a `base_url`
   pointing to `/s/<session_id>`.
2. The client sends real HTTP requests to `/s/<session_id>/...`. The server validates method (case-sensitive), path,
   query parameters (rejecting duplicate keys and malformed percent-escapes), `required_headers`, `forbidden_headers`
   (rejecting duplicate header keys), and exact JSON `body` (strict RFC 8259 UTF-8 JSON with no duplicate keys and exact
   numeric matching where `64` does not match `64.0`). The server replies with scripted statuses, header delays, bodies,
   timed chunked SSE frames, or premature connection closes.
3. The runner calls `POST /__tck/session/<session_id>/verify` to assert that the completed exchange count matches the
   scenario with zero request mismatches.
4. The runner checks client-side assertions on the typed response, model list, error variant, and observer `attempts`
   and `call_end` events. Streams must emit the exact sequence in `expected.chunks`, including chunks delivered before a
   terminal error. `"id": { "minted": "<prefix>" }` stands for an id the client mints: the prefix and a UUID.

## Behaviours tested per language

Some invariants are non-deterministic or invisible on the wire and are verified by each language's native test suite:

- Secret bytes are wiped when a provider or credential is closed or dropped.
- Plain `http://` loopback requests bypass HTTP proxies.
- Requests containing ill-formed Unicode are rejected (JSON fixtures cannot represent invalid Unicode).
- Limiter timers fire accurately and waiting callers are admitted in FIFO order.
- Concurrent calls across threads share a single retry budget.
- Exceptions or panics thrown by custom limiters or retry policies are contained per the specification.

Live vendor behaviour is verified separately by the opt-in smoke runner; see [CI and releases](ci-and-releases.md).

## Manifest and parity gate

`tck/manifest.json` is the authoritative index of every required Layer 1 and Layer 2 case ID. When a language runner
completes, it writes `tck-report-<lang>.json` at the repository root in the `TckReport` format defined in
`spec/schemas/tck-manifest.schema.json`.

`tck/verify_parity.py` validates `spec/schemas/*.schema.json`, verifies that every file under `tck/vectors/` and
`tck/wire/` is registered with matching IDs, and recomputes all JCS cassette digests. When `jsonschema` is installed,
it also validates `tck/manifest.json`, `tck/rules.json` and every `tck/wire/*.json` file against Draft 2020-12 schemas;
`--require-jsonschema` makes a missing package an error. Invoked with `--reports`, any failed, missing, or unknown case
ID exits non-zero.

Cases that cannot be expressed in a language (for example, Rust lacks an explicit `close` method and its header type
rejects line breaks at construction) are listed under `not_applicable` in `tck/manifest.json` with the affected
languages and reason. Runners report those cases under `not_applicable` rather than `passed`, and the parity gate fails
on any mismatch.

## Rules and their cases

`tck/rules.json` ties the specification to the tests in both directions. It lists every block of `spec/v0.3.md` (a
paragraph line, a list item, a table row or a code block) with a digest of its text, and under it the rules the block
states. Each rule quotes the specification and names what holds it:

| Field | Meaning |
| --- | --- |
| `cases` | Case IDs of `tck/manifest.json`. |
| `tests` | Groups of unit tests, for a rule whose input no fixture can carry. A group has a test in every language, or `why` says which language needs none. |
| `reason` | Why neither can hold the rule, such as a statement about scope. |

A block without `rules` explains or defines something and states no rule of its own.

`tck/verify_parity.py` fails when the text of a block changes, and prints the line and the new digest. Read the changed
text, give each new rule a case, and then update the block's entry. The verifier also fails when a case or a test the
map names is gone, and when no rule asks for a case: such a case enforces something the specification does not say.

## Running the suite

Use `just` recipes at the repository root to validate fixtures, test the loopback server, or run full language gates.

```sh
just check            # validate fixtures, test tck/server, run every implementation and parity gate
just tck-validate     # run tck/verify_parity.py on schemas, manifest, vectors, and wire files
just tck-server-test  # run unit tests for llm-client-tck-server
just tck-rust         # lint, test, and verify parity for Rust (also tck-ts, tck-python, tck-java, tck-go)
```

During local iteration, run a single language conformance entry point directly.

```sh
cargo test --manifest-path rust/Cargo.toml --test tck tck_conformance_100_percent
pnpm --dir ts exec vitest run tests/tck.test.ts -t "passes 100% of tck/manifest.json"
uv --directory python run pytest tests/test_tck.py -k test_tck_conformance_100_percent
./java/mvnw -B -f java/pom.xml -Dtest=TckConformanceTest#tckConformance100Percent test
go -C go test -race -count=1 -run TestTCKConformance100Percent ./...
```

## Adding TCK cases

Follow the cross-language workflow in [Changing behaviour](changing-behaviour.md) whenever adding or editing fixtures. A
case belongs in the TCK when all four criteria hold; otherwise it belongs in a language's own tests:

- It tests an explicit rule in `spec/v0.3.md` (add the spec rule first if missing).
- Its input reflects vendor documentation, a captured response, or a relevant standard.
- It asserts wire output or public return values, not internal implementation details.
- It is deterministic and runnable by every language.

To add a case:

1. Add the case to the matching suite in `tck/vectors/*.json` or `tck/wire/*.json` with a unique case ID.
2. Register the case ID in the same suite entry in `tck/manifest.json`, and under its rule in `tck/rules.json`.
3. Run `python3 tck/verify_parity.py --manifest tck/manifest.json --repo-root . --require-jsonschema` to check manifest
   alignment and Draft 2020-12 schema conformance.
4. Implement the behaviour and runner support in Rust first, then TypeScript, Python, Java, and Go. Run `just check` to
   confirm full parity before opening a pull request. See [CI and releases](ci-and-releases.md) for how CI runs these
   checks.
