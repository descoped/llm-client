# Descoped LLM Client

A direct, zero-framework LLM client library across Rust, TypeScript, Python, Java, and Go.

`llm-client` owns one boundary: **validated parameters & credentials → vendor wire request → typed response or chunk
stream**. There are no prompt template engines, chains, agent loops, memory stores, RAG pipelines, configuration-file
loaders, or proxy/gateway servers. Every language implementation is a standalone, first-class library citizen governed
by one normative specification ([spec/v0.1.md](spec/v0.1.md)) and one shared executable Conformance TCK
([tck/](tck/README.md)).

> **Status:** M0 (normative v0.1 spec + executable 111-case Conformance TCK), M1 (Rust North Star
> `descoped-llm-client`), and M2 (TypeScript `@descoped/llm-client`, Python `descoped-llm-client`, Java 25
> `io.descoped.llm:llm-client`, and Go `github.com/descoped/llm-client/go`) are all implemented and hardened at **100%
> parity** against `tck/manifest.json`. Java SNAPSHOTs (`0.1.0-SNAPSHOT`) publish from `main` CI to
> `https://maven.descoped.io/`; no public releases have been published yet.

## Design principles

- **Zero framework layer.** Thin, typed wire adapters directly over native HTTP clients — no orchestration abstractions
  between the caller and the model provider.
- **Standalone, config-library-free.** Core libraries never read config files or depend on YAML/TOML/dotenv/Spring/Viper
  libraries. Host applications own configuration loading and secret retrieval and pass plain typed parameters or plain
  maps directly into `llm-client`.
- **Three-way separation.** `ProviderKind` (wire protocol adapter), `ProviderProfile` (validated, secret-free config),
  and `ProviderCredential` (secret-bearing auth material held separately and referenced only by `CredentialRef`).
  `ProviderAuthMode` exposes a secret-free projection for health and status output.
- **Closed vocabularies, fail closed.** Every core sum type is matched exhaustively with no wildcard/default branch.
  Unknown parameter keys, incompatible credentials, duplicate tool names, unadvertised capabilities (before any network
  call), ambiguous model routes, and non-loopback `http://` base URLs are refused.
- **Secret safety.** Secrets never appear in string, debug, repr, JSON, logs, errors, or health output
  (`<redacted:kind>`). Rust wipes secrets with `zeroize`; Java holds secret bytes off-heap in guarded native memory via
  [safe-buffers](https://github.com/descoped/safe-buffers-project) (`io.descoped.safe`) and wipes on close; Go zeros
  secret byte slices on close.
- **Explicit budgets & streaming parity.** Callers always supply `model` and `max_tokens`. Opaque vendor reasoning
  signatures and encrypted reasoning tokens are round-tripped verbatim. One normative `StreamAggregator` state machine
  turns `StreamingChunk`s into the exact `LlmResponse` returned by `dispatch()`.
- **Production egress.** Configurable connect (`30 s`), unary deadline (`120 s`), streaming header (`600 s`), and
  raw-byte stream idle (`600 s`) timeouts, bounded `429`-only retries honouring `Retry-After` and cancellable while
  sleeping, safe diagnostic header capture, and native cancellation surfacing exclusively as `cancelled`.
- **Executable TCK parity.** Every language builds independently and MUST pass **100% of `tck/manifest.json`** against
  both Layer 1 pure vectors and Layer 2 real HTTP/SSE exchanges on the shared loopback `tck/server`.

## Repository layout and packages

| Path | Package / Artifact | Stack |
|---|---|---|
| [`spec/`](spec/v0.1.md) | Normative v0.1 specification & Draft 2020-12 JSON schemas | Language-agnostic |
| [`tck/`](tck/README.md) | Executable two-layer Conformance TCK (`vectors/`, `wire/`, `server/`, `verify_parity.py`) | Rust stdlib server + Python 3 parity gate |
| [`rust/`](rust/README.md) | `descoped-llm-client` (crates.io, lib `descoped_llm_client`) — **North Star** | Rust 2024, `reqwest` + `rustls`, `tokio`, `zeroize` |
| [`ts/`](ts/README.md) | `@descoped/llm-client` (npm) | TypeScript (strict ESM), Node 24/26, pnpm, Vitest, zero runtime deps |
| [`python/`](python/README.md) | `descoped-llm-client` (PyPI, import `descoped_llm_client`) | Python ≥3.11, Astral `uv`, `httpx` only, `asyncio`, `pytest`, `ruff`, `ty` |
| [`java/`](java/README.md) | `io.descoped.llm:llm-client` (Maven Central, JPMS `io.descoped.llm.client`) | Java 25, Maven (`./mvnw`), JDK `HttpClient`, `safe-buffers`, JUnit 6 |
| [`go/`](go/README.md) | `github.com/descoped/llm-client/go` (`go/v0.x.y`) | Go 1.26, stdlib-only (zero external runtime deps) |

## Supported wire protocols (v0.1)

- **`openai`** — OpenAI Responses API (`/v1/responses`, `min_output_tokens = 16`)
- **`openai_compatible`** — Chat Completions (`/v1/chat/completions`), Azure OpenAI deployments, and authless local loopback endpoints
- **`gemini`** — Google Gemini Generative Language API (`:generateContent` / `:streamGenerateContent?alt=sse`) and optional Vertex AI (`gcp_adc`)
- **`anthropic`** — Anthropic Messages API (`/v1/messages`, `x-api-key` or `oauth_bearer`)
- **`openrouter`** — OpenRouter Chat Completions dialect (`/api/v1/chat/completions`, `ProviderPreferences`, `upstream_route`)

## Local verification

```sh
just check       # validates JSON schemas, TCK vectors/wire scenarios, tck/server tests, and all 5 languages at 100% parity
just tck-rust    # runs fmt, clippy, 111-case TCK suite, and parity verification for rust/
just tck-ts      # runs typecheck, build, 111-case TCK suite, and parity verification for ts/
just tck-python  # runs ruff, ty, 111-case TCK suite, and parity verification for python/
just tck-java    # runs Maven build, javadoc check, 111-case TCK suite, and parity verification for java/
just tck-go      # runs gofmt, vet, race tests, 111-case TCK suite, and parity verification for go/
```

Note for Java 25+ callers: pass `--enable-native-access=io.descoped.safe` (module path) or
`--enable-native-access=ALL-UNNAMED` (classpath) on the JVM command line — required at launch so
`io.descoped.safe:safe-buffers` can allocate guarded off-heap memory.

## License

[Apache License 2.0](LICENSE).
