# Descoped LLM Client

A direct, zero-framework LLM client library across Rust, TypeScript, Python, Java, and Go.

`llm-client` owns one boundary: **validated parameters & credentials → vendor wire request → typed response or chunk
stream**. There are no prompt template engines, chains, agent loops, memory stores, RAG pipelines, configuration-file
loaders, or proxy/gateway servers. Every language implementation is a standalone, first-class library citizen governed
by one normative specification ([spec/v0.1.md](spec/v0.1.md)) and one shared executable Conformance TCK
([tck/](tck/README.md)).

> **Status:** pre-release. All five implementations pass **100%** of the Conformance TCK (`tck/manifest.json`).
> Java `0.1.0-SNAPSHOT` builds are available from `https://maven.descoped.io/`; nothing has been published to
> crates.io, npm, PyPI or Maven Central, and no Go module version is tagged yet.

## Design principles

- **Zero framework layer.** Thin, typed wire adapters directly over native HTTP clients — no orchestration abstractions
  between the caller and the model provider.
- **Standalone, config-library-free.** Core libraries never read config files or depend on YAML/TOML/dotenv/Spring/Viper
  libraries. Host applications own configuration loading and secret retrieval and pass plain typed parameters or plain
  maps directly into `llm-client`.
- **Three-way separation.** `ProviderKind` (wire protocol adapter), `ProviderProfile` (validated, secret-free config),
  and `ProviderCredential` (secret-bearing auth material held separately and passed when a provider is built).
  `ProviderAuthMode` exposes a secret-free projection for health and status output.
- **Closed vocabularies, fail closed.** Every core sum type is matched exhaustively with no wildcard/default branch.
  Unknown parameter keys, incompatible credentials, duplicate tool names, unadvertised capabilities (before any network
  call), ambiguous model routes, and non-loopback `http://` base URLs are refused.
- **Secret safety.** Secrets never appear in string, debug, repr, JSON, logs, errors, or health output
  (`<redacted:kind>`). Every concrete `LlmProvider` owns its own copy of secret bytes, wipes them on close/drop, and
  fails closed with `LlmProviderError.configuration` afterwards (so closing the caller's `ProviderCredential`
  immediately after creating a provider is safe in all five languages). Rust wipes secrets with `zeroize`; TypeScript
  zeros owned `Uint8Array` buffers on `close()` / `[Symbol.dispose]()`; Python zeros owned `bytearray` buffers on
  `aclose()`; Java holds secret bytes in private mutable byte arrays wiped on `close()` by default (zero JVM flags
  needed), with optional opt-in guarded native memory via
  [safe-buffers](https://github.com/descoped/safe-buffers-project) (`io.descoped.safe`); Go zeros secret byte slices on
  `Close()`.
- **Explicit budgets, ergonomic helpers & streaming parity.** Callers always supply `model` and `max_tokens`. Direct
  vendor factories (`openai`, `gemini`, `gemini_vertex`, `anthropic`, `openrouter`, `openai_compatible`, `azure_openai`)
  wrap validated `ProviderProfile` + `ProviderCredential` construction. `LlmResponse` projections (`text`, `thinking`,
  `tool_uses`, `to_assistant_message`, strict `parse_json`) and `Message` tool-result constructors preserve opaque
  vendor reasoning signatures and encrypted reasoning tokens verbatim across turns. One normative `StreamAggregator`
  state machine (and `collect_stream` / `ChunkStream.collect`) turns `StreamingChunk`s into the exact `LlmResponse`
  returned by `dispatch()`. `request.reasoning` is mapped by every dialect; on Anthropic it
  becomes adaptive thinking plus `output_config.effort` (`none` becomes `thinking: disabled`), and a model that does not
  accept it answers `400`, which surfaces as `status`.
  Every concrete provider implements live paginated `list_models()` (with Gemini Vertex
  `gcp_adc` and `ReplayProvider` failing closed with `configuration`).
- **Production egress.** Configurable connect (`30 s`), unary deadline (`120 s`), streaming header (`600 s`), and
  raw-byte stream idle (`600 s`) timeouts, bounded `429`-only retries honouring `Retry-After` and cancellable while
  sleeping, safe diagnostic header capture, and native cancellation surfacing exclusively as `cancelled`.
- **Record and replay.** `RecordingProvider` / `ReplayProvider` capture and replay provider exchanges as cassettes keyed by
  an RFC 8785 (JCS) request digest, for deterministic tests without network access.
- **Executable TCK parity.** Every language builds independently and MUST pass **100% of `tck/manifest.json`** against
  both Layer 1 pure vectors and Layer 2 real HTTP/SSE exchanges on the shared loopback `tck/server`.

## Repository layout and packages

| Path | Package / Artifact | Stack |
|---|---|---|
| [`spec/`](spec/v0.1.md) | Normative v0.1 specification & Draft 2020-12 JSON schemas | Language-agnostic |
| [`tck/`](tck/README.md) | Executable two-layer Conformance TCK (`vectors/`, `wire/`, `server/`, `verify_parity.py`) | Rust stdlib server + Python 3 parity gate |
| [`rust/`](rust/README.md) | `descoped-llm-client` (crates.io, lib `descoped_llm_client`) — **North Star** | Rust 2024, `reqwest` + `rustls`, `tokio`, `zeroize` |
| [`ts/`](ts/README.md) | `@descoped/llm-client` (npm) | TypeScript (strict ESM), Node >=24 (CI runs 24 and 26), pnpm, Vitest, zero runtime deps |
| [`python/`](python/README.md) | `descoped-llm-client` (PyPI, import `descoped_llm_client`) | Python ≥3.11, Astral `uv`, `httpx` only, `asyncio`, `pytest`, `ruff`, `ty` |
| [`java/`](java/README.md) | `io.descoped.llm:llm-client` (JPMS `io.descoped.llm.client`) | Java 25, Maven (`./mvnw`), JDK `HttpClient`, optional `safe-buffers`, JUnit 6 |
| [`go/`](go/README.md) | `github.com/descoped/llm-client/go` (`go/v0.x.y`) | Go 1.26, stdlib-only (zero external runtime deps) |

The registry names are publishing targets; none is published yet. Every language's tests build `tck/server` with `cargo`
and run `tck/verify_parity.py` with `python3`, so a Rust toolchain and Python 3 are needed next to the language's own.

## Supported wire protocols (v0.1)

- **`openai`** — OpenAI Responses API (`/v1/responses`, `min_output_tokens = 16`); its `base_url` may point at any Responses-compatible endpoint (see below)
- **`openai_compatible`** — Chat Completions (`/v1/chat/completions`), Azure OpenAI deployments, and authless local loopback endpoints
- **`gemini`** — Google Gemini Generative Language API (`:generateContent` / `:streamGenerateContent?alt=sse`) and optional Vertex AI (`gcp_adc`)
- **`anthropic`** — Anthropic Messages API (`/v1/messages`, `x-api-key` or `oauth_bearer`)
- **`openrouter`** — OpenRouter Chat Completions dialect (`/api/v1/chat/completions`, `ProviderPreferences`, `upstream_route`)

### Chat Completions or Responses

OpenAI recommends Responses for new projects and keeps Chat Completions supported. Its newest models serve tool calls on Responses only (see [OpenAI's migration guide](https://developers.openai.com/api/docs/guides/migrate-to-responses) for which), so both wires stay:

- `openai_compatible` speaks Chat Completions: local servers, gateways, and Azure OpenAI deployments (`azure_openai`).
- `openai` speaks Responses, and its `base_url` can point at any Responses-compatible endpoint: Ollama and vLLM (stateless use only; this client never sends `previous_response_id`), or Azure OpenAI's v1 route with `https://<resource>.openai.azure.com/openai` and the model set to the deployment name (per Microsoft's documentation; only the Ollama route has been run live here). The client appends `/v1/responses` and `/v1/models` itself, so leave `/v1` off the base URL. `openai` always takes an `api_key`; a keyless local server gets any placeholder.
- Against the same server and prompt, `openai` (Responses) surfaces reasoning text; `openai_compatible` does not read the `reasoning` and `reasoning_content` fields that some Chat Completions servers return.

## Observing calls

`ClientOptions.observer` takes one object with two callbacks (`spec/v0.1.md` §6.5). `on_attempt_end` fires after every HTTP attempt with the status, the safe response headers (the request id and the rate-limit headers, on success too), the duration and the retry wait that follows a `429`. `on_call_end` fires once per call with the outcome (`ok`, `error`, or `abandoned` for a stream closed early), the number of attempts, the time to the first output chunk of a stream, and the error kind. The events hold nothing else: no bodies, URLs, credentials or model output. An observer that throws never changes a call. Logging, metrics and tracing are built on top of it by the caller; none is built in.

## One credential, many models

A `ProviderProfile` is an endpoint, a dialect and a `serves` list; you pass the credential when the provider is built. With
`serves` empty it serves every catalog model of its provider, so one OpenRouter key, one profile and one catalog entry per model route `anthropic/…`, `openai/…` and `google/…` ids alike. The
model is chosen per request; nothing is registered per model, and the credential is never repeated.

## Keeping the catalog in step with the platform

`reconcile_catalog(kind, catalog, listed)` is a pure function: given the models a platform lists (`list_models()`) and your
catalog, it returns `uncataloged` (listed, but not in your catalog: add them) and `unlisted` (in your catalog, but not
available to this credential). It makes no network call and changes nothing.

## Local verification

```sh
just check       # validates JSON schemas, TCK vectors/wire scenarios, tck/server tests, and all 5 languages at 100% parity
just tck-rust    # runs fmt, clippy, TCK suite, and parity verification for rust/
just tck-ts      # runs typecheck, build, TCK suite, and parity verification for ts/
just tck-python  # runs ruff, ty, TCK suite, and parity verification for python/
just tck-java    # runs Maven build, javadoc check, TCK suite, and parity verification for java/
just tck-go      # runs gofmt, vet, race tests, TCK suite, and parity verification for go/
```

Note for Java 25+ callers: default secret storage (`SecretStorage.HEAP`) requires no optional dependencies or JVM
flags. To opt into off-heap guarded native memory via optional `io.descoped.safe:safe-buffers`, add it to your
dependencies, pass `--enable-native-access=io.descoped.safe` (module path) or `--enable-native-access=ALL-UNNAMED`
(classpath), and enable `-Dio.descoped.llm.client.safeBuffers=true` (or `SecretStorage.SAFE_BUFFERS`).

## Opt-in live vendor smoke tests

Every language includes an opt-in live vendor smoke suite (never executed in PR CI) that exercises unary text,
streaming + `StreamAggregator`, multi-turn `tool_use` → `tool_result` round-trip (preserving opaque signatures),
`ResponseFormat.json_schema` structured output, and live `list_models()` against real provider endpoints. The same
runner is also self-tested against loopback fixtures (`tck/smoke-selftest/`) during `just check` so it never drifts.

```sh
# Export one or more vendor credentials, then run all 5 languages or a single target:
export OPENAI_API_KEY=...          # optional: SMOKE_OPENAI_MODEL (default: gpt-6-luna), SMOKE_OPENAI_BASE_URL
export GEMINI_API_KEY=...          # or GOOGLE_API_KEY; optional: SMOKE_GEMINI_MODEL (default: gemini-3.5-flash-lite), SMOKE_GEMINI_BASE_URL
export ANTHROPIC_API_KEY=...       # optional: SMOKE_ANTHROPIC_MODEL (default: claude-sonnet-4-6), SMOKE_ANTHROPIC_BASE_URL
export OPENROUTER_API_KEY=...      # optional: SMOKE_OPENROUTER_MODEL (default: openai/gpt-6-luna), SMOKE_OPENROUTER_BASE_URL
# Azure OpenAI: AZURE_OPENAI_API_KEY + AZURE_OPENAI_ENDPOINT + AZURE_OPENAI_DEPLOYMENT (+ optional SMOKE_AZURE_API_VERSION, SMOKE_AZURE_MODEL)
# Local / OpenAI-compatible: SMOKE_COMPAT_BASE_URL + SMOKE_COMPAT_MODEL (+ optional SMOKE_COMPAT_API_KEY)
# `just smoke` fails when no vendor env vars are configured, so a green run made at least one live call.

just smoke          # runs live smoke checks across Rust, TypeScript, Python, Java, and Go
just smoke-rust     # single-language live smoke run (also smoke-ts, smoke-python, smoke-java, smoke-go)
```

## License

[Apache License 2.0](LICENSE).
