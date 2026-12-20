---
title: Conformance suite
description: >-
  Layer 1 vectors, Layer 2 wire scenarios, the loopback server and the parity gate that hold all five implementations
  alike.
order: 3
---

# Conformance suite

The shared [TCK](../glossary.md#tck) under `tck/` turns the [specification](specification.md) into executable checks.
Rust, TypeScript, Python, Java, and Go each run the same fixtures and must pass every case listed in
`tck/manifest.json`.

![Architecture of the shared conformance suite](images/tck-architecture.svg)

## Layer 1 pure JSON vectors

Files under `tck/vectors/` hold deterministic test cases that each language executes in process with no network I/O.

| File | What it verifies |
| --- | --- |
| `cassette-digest.json` | RFC 8785 (JCS) canonical JSON serialization, UTF-16 key sorting, SHA-256 request digests, and `ReplayProvider` replay and strict cassette loading. |
| `catalog-reconciliation.json` | `reconcile_catalog` diffing against live model lists, code-point sorting, deduplication, and alias exclusion. |
| `credential-redaction.json` | `<redacted:kind>` formatting, `auth_mode`, header-injection refusal, incompatible or absent credentials, and OpenRouter header checks. |
| `message-helpers.json` | `tool_result`, `tool_error`, and `tool_results` user-message builders, including refusal of empty tool-result lists. |
| `model-routing.json` | `resolve_model_route` canonical and alias matching, explicit `serves` precedence, fail-closed ambiguity errors, and the `refuse_ambiguous_routes` start-up check (a case names it in `operation`). |
| `profile-validation.json` | `ProviderProfile` normalization, loopback `http://` rules, Azure field pairing, and `ProfileError` rejections. |
| `request-decoding.json` | The strict JSON form of `LlmRequest`: unknown keys on `tool_choice`, `response_format`, media source and provider tool variants, unit variants included, and a `strict` that is not a boolean are refused. |
| `response-helpers.json` | `text`, `thinking`, `tool_uses`, verbatim `to_assistant_message` signature preservation, and strict `parse_json`. |
| `limiter-aimd.json` | `AimdParams` validation and `AimdCore` sequences on a fixed clock: admission, queueing, growth on good answers, one cut per overload epoch, hinted pauses, queue-wait refusals, withdrawal, and key order. |
| `retry-policy.json` | Shipped policy construction and `decide` (budgets, equal-jitter backoff with a fixed `random`, long hints, `max_elapsed`), `retry-after-ms` and `Retry-After` delay hints, and the `429` reason per provider kind. |
| `safe-headers.json` | `capture_safe_headers` allowlist matching, secret omission, duplicate value joining, and `<non-ascii>` rendering. |
| `schema-dialect.json` | `validate_dialect` (each refused keyword, format, `$ref` rule and limit, at its JSON pointer), OpenAI `is_strict_conformant`, and `coerce_via_tool_use` / `extract_coerced_response` round-trips. |
| `sse-parser.json` | LF and CRLF framing, split chunks and split characters, multi-line `data:`, comments, BOM handling, EOF flush, `>32 MiB` line refusal (also for a line that never ends), and the 32 MiB event cap. |
| `stream-aggregator.json` | `StreamAggregator` state machine, split deltas, signed thinking, tool-use promotion, and `AggregatorError` variants. |

## Layer 2 wire scenarios and loopback server

Files under `tck/wire/` script real HTTP and SSE exchanges against a standalone Rust loopback server in `tck/server/`.

| File | What it verifies |
| --- | --- |
| `anthropic.json` | Messages API unary and SSE calls, API-key and OAuth-bearer auth, three-bucket usage, adaptive reasoning, signed thinking, mid-stream errors, spend-limit `429`s, and no retry after a `2xx` head. |
| `embeddings.json` | `embed` on every kind that has it: request bodies, vectors as numbers and as base64, their order by index, refused and incomplete answers, a text that is too long, preflight refusals, retries, observer events, and the kinds without an `Embedder`. |
| `transcription.json` | `transcribe` on every kind that has it: multipart and JSON bodies, text, languages, times, speakers and usage, answers that lack what was asked for, preflight refusals, a retry that sends the same recording again, observer events, and the kinds without a `Transcriber`. |
| `images.json` | `generate_image` on every kind that has it: new images and changed ones, every field, media types stated and read from the first bytes, drafts left out, refused prompts, answers without an image, preflight refusals, observer events, and the kinds without an `ImageGenerator`. |
| `speech.json` | `generate_speech` on every kind that has it: request bodies with every field, the audio as the body of the answer and its media type as sent, unstated or of another kind, Gemini's audio part, answers without audio or cut off, preflight refusals, and the kinds without a `SpeechGenerator`; `generate_speech_stream` on the same kinds: the body as audio chunks while it arrives, Gemini's event stream, retries before the head, a body cut off or idle, and a stream left early. |
| `gemini.json` | `generateContent` unary and `?alt=sse` streaming, `thoughtSignature` echo, tool-name recovery, safety filtering, encoded path segments, and `ResilientRetry` backoff on a `503`. |
| `list-models.json` | `list_models` across all five adapters, pagination, Vertex refusal, `429` retry, `302` refusal, and pagination cycle or page-cap errors. |
| `openai-chat.json` | Chat Completions over loopback and Azure deployment URLs, streaming usage, tool-name deduplication, refusal parity, body size caps, and Azure's `retry-after-ms`. |
| `openai-responses.json` | Responses API unary and SSE calls, `429` retry and exhaustion, the shipped and scripted retry policies, quota `429`s, recording and AIMD limiters, timeouts, keep-alives, cancellation, broken connections, `302` refusal, observer events, and stream abandonment. |
| `openrouter.json` | Attribution headers, provider preferences, `upstream_route` cost and receipt projection, `402` configuration errors, and `502` transient errors. |
| `preflight.json` | Zero-network (`exchanges: []`) preflight refusals for cancellation, empty models, `min_output_tokens`, blank and duplicate tool names, schema dialect, `top_k` on each OpenAI-family kind, reasoning `none` and `strict` tools on Gemini, images and documents, provider tools, computer use, a closed provider and capabilities, and the order of the checks. |

Each language runner starts `llm-client-tck-server --wire-dir tck/wire --port 0`, reads `TCK_SERVER_URL` from stdout,
and runs every scenario through an isolated HTTP session.

1. The runner calls `POST /__tck/session` with `{"scenario_id": "..."}` and receives a `session_id` and a `base_url`
   pointing to `/s/<session_id>`.
2. The client under test sends real requests to `/s/<session_id>/...`. The server checks method, path, query
   parameters, `required_headers`, `forbidden_headers`, and the exact JSON `body`.
   The method matches case-sensitively; a header or query key sent twice or a malformed query escape fails; when a
   scenario checks the body, it must be UTF-8 JSON in the RFC 8259 grammar with no duplicate keys, and numbers compare
   exactly (`64` does not match `64.0`). It
   then replies with scripted statuses, header delays, bodies, or timed chunked SSE frames, or closes the connection
   before the answer or its body is complete.
3. The runner calls `POST /__tck/session/<session_id>/verify` to assert that the completed exchange count matches the
   scenario and that the server recorded zero request mismatches.
4. The runner checks client-side assertions on the typed response, model list, error variant, and observer
   `attempts` and `call_end` events. A stream must deliver exactly the chunks in `expected.chunks`, before an error too.

## What the suite does not prove

Some rules cannot be shown by a request, a response or a return value, or not the same way on every run. Each language
proves these in its own tests:

- Secret bytes are wiped when a provider or credential is closed.
- A plain `http://` request never goes through a proxy.
- A request holding text that is not well-formed Unicode is refused; a fixture cannot carry such text.
- The limiter's timers work, and threads that wait for it are served in order.
- Calls on several threads share one retry budget.
- A caller's own limiter or retry policy that throws is contained as the specification says.

How real vendors answer is checked by the live runs (see [CI and releases](ci-and-releases.md)).

## Manifest and parity gate

`tck/manifest.json` is the authoritative index of every required Layer 1 and Layer 2 case ID. When a language runner
finishes, it writes `tck-report-<lang>.json` at the repository root in the `TckReport` format defined in
`spec/schemas/tck-manifest.schema.json`.

`tck/verify_parity.py` validates `spec/schemas/*.schema.json`, checks that every file under `tck/vectors/` and
`tck/wire/` is registered with matching IDs, and recomputes all JCS cassette digests. When the
`jsonschema` package is installed it also validates `tck/manifest.json` and every `tck/wire/*.json` file against the
Draft 2020-12 schemas; with `--require-jsonschema` a missing package is an error. When invoked
with `--reports`, any failed, missing, or unknown case ID exits non-zero.

A few cases cannot be written in every language: Rust has no `close`, for example, and its header type refuses a line
break. `not_applicable` in the manifest lists each such case with its languages and the reason. The runner reports it
under `not_applicable`, never under `passed`, and the gate fails when the two lists differ.

## Running the suite

Use `just` recipes at the repository root to validate fixtures, test the loopback server, or run full language gates.

```sh
just check            # validate fixtures, test tck/server, run all five implementations and parity gate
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

## Adding a vector or wire scenario

Follow the cross-language workflow in [Changing behaviour](changing-behaviour.md) whenever adding or editing fixtures.
A case belongs in the TCK when all four hold; otherwise the check belongs in a language's own tests:

- It proves a rule the spec states. If the spec has no sentence for it, write the sentence first.
- Its input occurs: it comes from vendor documentation, a captured response, or a standard.
- It checks what the vendor receives or the caller gets, not how a language does it inside.
- It gives the same result on every run, and every language runs it.

Then:

1. Add the case to the matching suite in `tck/vectors/*.json` or `tck/wire/*.json` using a unique case ID.
2. Register the case ID in the same suite entry in `tck/manifest.json`.
3. Run `python3 tck/verify_parity.py --manifest tck/manifest.json --repo-root . --require-jsonschema` to check manifest
   alignment and Draft 2020-12 schema conformance.
4. Implement the behaviour and runner support in Rust first, then TypeScript, Python, Java, and Go. Run `just check` to
   confirm full parity before opening a pull request. See [CI and releases](ci-and-releases.md) for how CI runs these
   checks.
