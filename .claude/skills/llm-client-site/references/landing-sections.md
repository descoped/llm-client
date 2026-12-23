# The landing page, section by section

For each section: the question it answers, what it is about, where the code proves it, the row kind and the figure
idea. This is a brief for drafting, not copy. Every point is a lead: read the code before it becomes a sentence, and
use the product inventory for files. Two rules hold for every section: no problem-and-solution framing, and no claim
without its place in the code or a run.

## Contents

- 1 to 8: the unified API, request lifecycle, preflight & secrets, typed replay, switching models, streaming, modalities
  and provider tools
- 9 to 12: pluggable resilience, observability & OpenTelemetry, six native languages and offline cassettes
- 13 to 16: conformance suite, scope, documentation and install

## 1 One unified API across every vendor (row-wide, code beside text; no figure, the topology follows in section 2)

- **Question**: What do I write to get an answer from a model?
- **About**: one request type, one response type, one call (`dispatch`, `dispatch_stream`). The provider kinds and
  the wire each one speaks: `anthropic` (Messages), `openai` (Responses), `openai_compatible` (Chat Completions, Azure,
  a local server on loopback), `gemini` (Developer API and Vertex), `openrouter`. The caller supplies `model` and
  `max_tokens` every time.
- **Code**: spec §3 and §7, the adapters, the seven direct vendor factories. Show one complete call in one language;
  the next section covers the others.

## 2 Request lifecycle and architecture (row-wide, the topology figure beside short text; first picture after the hero)

- **Question**: What happens between my code and the vendor, and what is in llm-client?
- **About**: the topology of `docs/images/topology.svg`: your code, the provider (built from a profile and a
  credential, refuses a bad request first), the adapter for the provider kind, egress, the typed response; the
  cassettes that wrap a provider and the observer that watches it. Say it in a few sentences and let the figure carry
  the rest; link to `docs/how-it-works.md`, which owns the explanation.
- **Code**: the provider and adapter files, egress, the facade; the inventory's tables.
- **Figure**: the same diagram as the docs, redrawn as a living SVG: a request moves down through the parts to the
  vendor and the response comes back up (one still frame under reduced motion). The words on it are the docs'
  words.

## 3 Preflight validation and secret safety (row-thirds)

- **Question**: What does the library validate preflight, and how does it handle credentials?
- **About**: three groups of local checks before opening a socket: credentials and secret hygiene (`<redacted:kind>`,
  provider-owned copies wiped on close, zero runtime deps in TS/Go, `httpx` only in Python, no redirects), strict
  request and capability checks (unknown keys, empty/duplicate tool names, unadvertised capabilities), and strict
  endpoints and routing (loopback-only `http://`, strict ASCII host authorities, unambiguous model routing).
- **Code**: preflight, profile and credential files, the secrets invariants, preflight scenarios.

## 4 Typed responses and verbatim multi-turn replay (row-wide, code beside text)

- **Question**: What does a response contain, and what can I do with it?
- **About**: text, thinking, tool uses, usage with each vendor's accounting stated, the finish reason; opaque
  signatures and encrypted or redacted thinking kept verbatim so a conversation can be replayed;
  `to_assistant_message`, `Message` tool-result constructors, strict `parse_json`.
- **Code**: types, the facade, spec §4 to §5. Say the accounting rule once (the OpenAI output count already includes
  reasoning tokens).

## 5 Switch models mid-conversation (row-wide, code beside text)

- **Question**: Can another model continue the conversation?
- **About**: the application owns `messages`, so the next request can name another model or go to another provider;
  what the new model gets, what is left out, and when a switch is useful. The example was run against hosted APIs.
- **Code**: the rule for blocks of another provider in the spec, the adapters, `to_assistant_message`.

## 6 Streaming with unary parity (row-wide, code)

- **Question**: Do I get a different result if I stream?
- **About**: a typed chunk vocabulary; a bounded server-sent-events parser; one aggregator that produces the response
  `dispatch` would have, finish reason included; `collect_stream`.
- **Code**: sse and aggregator files, the streaming TCK scenarios (`streaming-tool-call-parity`).
- **Figure**: chunks arrive on a line and fold into the response, ending at the same box as the plain call.

## 7 Embeddings, transcription, speech and images (row-wide; a table beside the text)

- **Question**: Can I use the same library for embeddings, audio and images?
- **About**: the embedder, transcriber, speech generator and image generator a provider gives out where its vendor
  offers one; the hosted vendors and the servers on your own machine (diffusion models included) for each.
- **Code**: the embedder, transcriber, speech generator and image generator and their adapters;
  `docs/guide/embeddings.md`, `transcription.md`, `speech.md` and `images.md` hold the tables.

## 8 Provider-hosted tools and computer use (row-wide; a table beside the text)

- **Question**: Can the model search the web, run code or call MCP servers through this library?
- **About**: `provider_tools` and the vendors of each tool, computer use, images and PDFs in tool results, strict
  tools.
- **Code**: the provider tool types and adapters; `docs/guide/provider-tools.md` and `computer-use.md`.

## 9 Pluggable retries, timeouts and limiters (row-thirds)

- **Question**: How do timeouts, retries, rate limiting and cancellation work, and can I plug in my own?
- **About**: per-phase timeouts (connect, unary deadline, awaiting response, stream idle), default `RateLimitRetry`,
  opt-in `ResilientRetry` with shared retry budget, optional `AimdLimiter`, `NoRetry` and custom `RetryPolicy` /
  `Limiter`, plus native cancellation in every language.
- **Code**: egress, retry and limiter files, retry-policy and limiter vectors, cancellation scenarios.

## 10 Observability with hooks and OpenTelemetry (row-wide, code)

- **Question**: How do I trace and monitor calls without built-in logging?
- **About**: `ClientOptions.observer` (`on_attempt_end`, `on_call_end`, zero prompts/answers/URLs/secrets, contained
  failures) plus optional per-language OpenTelemetry packages (`otel/`, GenAI semantic conventions) and Grafana
  dashboard.
- **Code**: spec §6.5, observer files, `otel/`.

## 11 Native clients for six languages (row-wide; a small table beside the text)

- **Question**: Does it fit my stack, and is it the same everywhere?
- **About**: Rust (2024), TypeScript (Node 24+, zero runtime dependencies), Python (3.11+, `httpx` only), Java 25 /
  Kotlin JVM 25+ (JPMS, optional `safe-buffers` and `jspecify`), Go (1.26, standard library only).
- **Code**: the language READMEs, `docs/guide/names.md`.

## 12 Offline testing with cross-language cassettes (row-wide, code)

- **Question**: How do I test code that calls a model?
- **About**: `RecordingProvider` and `ReplayProvider`; a cassette written in one language replays in another (spec §6.4);
  replay is deterministic and refuses a request it has no answer for.
- **Code**: cassette files and vectors.

## 13 One specification, one conformance suite (row-halves, then a figure)

- **Question**: Why should I trust that they behave the same?
- **About**: the order a change takes (spec, shared tests, Rust, then the other languages); Layer 1 vectors, Layer 2
  wire scenarios against a loopback server, the parity gate. This is the section for why the repository is built as it
  is. Do not write case counts.
- **Code**: `spec/`, `tck/`, `tck/verify_parity.py`, the justfile.
- **Figure**: one specification feeds one test suite that checks every implementation.

## 14 Strict scope, zero framework lock-in (row-thirds)

- **Question**: What will I have to build myself?
- **About**: facts of scope, not apologies: no chains, prompt templates, memory stores, retrieval
  pipelines, config-file loaders or proxy servers; no tool executor, no router, no bound-model object. The reason for
  each is the same boundary: validated parameters and credentials in, vendor wire request out, typed response or chunk
  stream back.
- **Code**: the invariants in `.claude/CLAUDE.md`, the facade.

## 15 Documentation for developers and AI assistants (row-wide)

- **Question**: Can an assistant write correct code with this from the docs alone?
- **About**: `llms.txt`, a description on every page, complete examples in every language, the name table, closed
  vocabularies listed in full, the normative specification. Say what is true; do not name a particular assistant.
- **Code**: the site's `llms.txt` route and the docs.

## 16 Add it to your project (row-wide, code)

- **Question**: How do I start?
- **About**: nothing is published to a registry yet; show the from-source install for each language and the first call,
  then links to the guide, the per-language pages and the specification. Rewritten in each release's follow-up change.
- **Code**: each language's README and manifest.
