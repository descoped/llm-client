# The landing page, section by section

For each section: the question it answers, what it is about, where the code proves it, the row kind and the figure
idea. This is a brief for drafting, not copy. Every point is a lead: read the code before it becomes a sentence, and
use the product inventory for files. Two rules hold for every section: no problem-and-solution framing, and no claim
without its place in the code or a run.

## Contents

- 1 to 7: the call, how it travels, its result and what else a provider offers
- 8 to 11: what the library does around the call
- 12 to 15: how it is built and how to start

## 1 One call that works with every vendor (row-wide, code beside text; no figure, the topology follows in section 2)

- **Question**: What do I write to get an answer from a model?
- **About**: one request type, one response type, one call (`dispatch`, `dispatch_stream`). The provider kinds and
  the wire each one speaks: `anthropic` (Messages), `openai` (Responses), `openai_compatible` (Chat Completions, Azure,
  a local server on loopback), `gemini` (Developer API and Vertex), `openrouter`. The caller supplies `model` and
  `max_tokens` every time.
- **Code**: spec §3 and §7, the adapters, the seven direct vendor factories. Show one complete call in one language;
  the next section covers the others.

## 2 How a call travels from your code to the vendor (row-wide, the topology figure beside short text; first picture after the hero)

- **Question**: What happens between my code and the vendor, and what is in llm-client?
- **About**: the topology of `docs/images/topology.svg`: your code, the provider (built from a profile and a
  credential, refuses a bad request first), the adapter for the provider kind, egress, the typed response; the
  cassettes that wrap a provider and the observer that watches it. Say it in a few sentences and let the figure carry
  the rest; link to `docs/how-it-works.md`, which owns the explanation.
- **Code**: the provider and adapter files, egress, the facade; the inventory's tables.
- **Figure**: the same diagram as the docs, redrawn as a living SVG: a request moves down through the parts to the
  vendor and the response comes back up (one still frame under reduced motion). The words on it are the docs'
  words.

## 3 The same library in six languages (row-wide; a small table beside the text)

- **Question**: Does it fit my stack, and is it the same everywhere?
- **About**: Rust (2024), TypeScript (Node 24 and later, no runtime dependency), Python (3.11 and later, `httpx`
  only), Java (25, JPMS), Go (1.26, standard library only). The idiom differs (cancellation, closing, async model);
  the behaviour does not, because each passes the whole shared test suite.
- **Code**: the language READMEs, the name table in the guide, the inventory's "Differences by language".

## 4 What comes back is typed (row-wide, code beside text)

- **Question**: What does a response contain, and what can I do with it?
- **About**: text, thinking, tool uses, usage with each vendor's accounting stated, the finish reason; opaque
  signatures and encrypted or redacted thinking kept verbatim so a conversation can be replayed;
  `to_assistant_message`, `Message` tool-result constructors, strict `parse_json`.
- **Code**: types, the facade, spec §4 to §5. Say the accounting rule once (the OpenAI output count already includes
  reasoning tokens).

## 5 Streaming ends in the same response as a plain call (row-wide, code)

- **Question**: Do I get a different result if I stream?
- **About**: a typed chunk vocabulary; a bounded server-sent-events parser; one aggregator that produces the response
  `dispatch` would have, finish reason included; `collect_stream`.
- **Code**: sse and aggregator files, the streaming TCK scenarios (`streaming-tool-call-parity`).
- **Figure**: chunks arrive on a line and fold into the response, ending at the same box as the plain call.

## 6 Embeddings, transcription, speech and images from the same provider (row-wide; a table beside the text)

- **Question**: Can I use the same library for embeddings, audio and images?
- **About**: the embedder, transcriber, speech generator and image generator a provider gives out where its vendor
  offers one; the hosted vendors and the servers on your own machine (diffusion models included) for each.
- **Code**: the embedder, transcriber, speech generator and image generator and their adapters;
  `docs/guide/embeddings.md`, `transcription.md`, `speech.md` and `images.md` hold the tables.

## 7 Tools the vendor runs during a call (row-wide; a table beside the text)

- **Question**: Can the model search the web, run code or call MCP servers through this library?
- **About**: `provider_tools` and the vendors of each tool, computer use, images and PDFs in tool results, strict
  tools.
- **Code**: the provider tool types and adapters; `docs/guide/provider-tools.md` and `computer-use.md`.

## 8 Checked before anything is sent (row-thirds)

- **Question**: What does the library refuse, and what does it do with my key?
- **About**: three groups of refusals before any network call: parameters (unknown keys, empty or duplicate tool names,
  capabilities the model lacks), credentials (incompatible kind, not printable ASCII) and addresses (non-loopback
  `http://`, Azure fields on the wrong kind, ambiguous model routes). Secrets: never in any output (`<redacted:kind>`),
  each provider keeps its own copy and wipes it on close.
- **Code**: preflight, profile and credential files, the secrets lines of the invariants, the preflight scenarios.

## 9 Retries, timeouts and cancellation (row-thirds)

- **Question**: What happens when the network or the vendor is slow or says no?
- **About**: timeouts and their names (connect, unary deadline, awaiting response, stream idle) with defaults read from
  the code; retries for 429 only, honouring `Retry-After`, cancellable while waiting; redirects never followed;
  cancellation as one error kind in every language.
- **Code**: egress files, retry-policy vectors, the cancel scenarios.

## 10 Watch every attempt with one hook (row-wide, code)

- **Question**: How do I see what the client did without changing my calls?
- **About**: `ClientOptions.observer`, two callbacks: attempt end (status, safe headers, duration, the wait before a
  retry) and call end (outcome, attempts, time to first output). Closed events with no bodies, URLs or secrets; an
  observer that fails never changes a call. Metrics, traces and logs are built on it by the caller.
- **Code**: spec §6.5, the observer files, the observer scenarios.

## 11 Test your code without a network (row-wide, code)

- **Question**: How do I test code that calls a model?
- **About**: `RecordingProvider` and `ReplayProvider`; a cassette written in one language replays in another (spec §6.4);
  replay is deterministic and refuses a request it has no answer for.
- **Code**: cassette files and vectors.

## 12 One specification and one test suite for every language (row-halves, then a figure)

- **Question**: Why should I trust that they behave the same?
- **About**: the order a change takes (spec, shared tests, Rust, then the other languages); Layer 1 vectors, Layer 2
  wire scenarios against a loopback server, the parity gate. This is the section for why the repository is built as it is.
  Do not write case counts.
- **Code**: `spec/`, `tck/`, `tck/verify_parity.py`, the justfile.
- **Figure**: one specification feeds one test suite that checks every implementation.

## 13 What llm-client leaves out on purpose (row-thirds)

- **Question**: What will I have to build myself?
- **About**: facts of scope, not apologies: no chains, prompt templates, memory stores, retrieval
  pipelines, config-file loaders or proxy servers; no tool executor, no router, no bound-model object. The reason for
  each is the same boundary: validated parameters and credentials in, vendor wire request out, typed response or chunk
  stream back.
- **Code**: the invariants in `.claude/CLAUDE.md`, the facade.

## 14 Written for developers and AI assistants (row-wide)

- **Question**: Can an assistant write correct code with this from the docs alone?
- **About**: `llms.txt`, a description on every page, complete examples in every language, the name table, closed
  vocabularies listed in full, the normative specification. Say what is true; do not name a particular assistant.
- **Code**: the site's `llms.txt` route and the docs.

## 15 Add it to your project (row-wide, code)

- **Question**: How do I start?
- **About**: nothing is published to a registry yet; show the from-source install for each language and the first call,
  then links to the guide, the per-language pages and the specification. Rewritten in each release's follow-up change.
- **Code**: each language's README and manifest.
