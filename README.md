# Descoped LLM Client

A direct, zero-framework LLM client library across TypeScript, Python, and Java.

`llm-client` owns one boundary: **configuration and credentials → vendor wire request → typed response or chunk stream**.
There are no prompt template engines, chains, agent loops, memory stores, RAG pipelines, or proxy/gateway servers.
Underneath that boundary, every language implementation enforces the same production discipline against one normative
specification and one shared conformance test kit.

> **Status:** repository bootstrap. The normative v0.1 specification, JSON schemas, shared conformance fixtures, and
> language packages are being introduced in milestones (M0–M4). No packages have been published yet.

## Design principles

- **Zero framework layer.** Thin, typed wire adapters directly over native HTTP clients — no orchestration abstractions
  between the caller and the model provider.
- **Three-way separation.** `ProviderKind` (wire protocol adapter), `ProviderProfile` (validated, secret-free config),
  and `ProviderCredential` (secret-bearing auth material held in a separate `CredentialStore` and referenced only by
  `CredentialRef`). `ProviderAuthMode` exposes a secret-free projection for health and status output.
- **Closed vocabularies, fail closed.** Every core sum type is matched exhaustively with no wildcard/default branch.
  Unknown config keys, incompatible credentials, unadvertised capabilities (before any network call), ambiguous model
  routes, and non-loopback `http://` base URLs are refused.
- **Secret safety.** Secrets never appear in string, debug, repr, JSON, logs, errors, or health output
  (`<redacted:kind>`). In Java, secret bytes live in guarded native memory via
  [safe-buffers](https://github.com/descoped/safe-buffers-project) (`io.descoped.safe`) and are wiped on close.
- **Explicit budgets & streaming parity.** Callers always supply `model` and `max_tokens`. Opaque vendor reasoning
  signatures are round-tripped verbatim. One normative `StreamAggregator` state machine turns `StreamingChunk`s into the
  exact `LlmResponse` returned by `dispatch()`.
- **Production egress.** Separate unary request deadlines and streaming header + per-chunk idle timeouts, bounded
  `429`-only retries honouring `Retry-After` and cancellable while sleeping, safe diagnostic header capture, and native
  cancellation surfacing exclusively as `cancelled`.
- **Single behavioural truth.** Every language builds independently and passes 100% of the shared `conformance/` JSON
  fixtures and recorded wire cassettes.

## Planned packages and layout

| Path | Package | Stack |
|---|---|---|
| `spec/` | Normative v0.1 specification and JSON schemas | Language-agnostic |
| `conformance/` | Shared JSON test vectors and wire cassettes | Language-agnostic |
| `ts/` | `@descoped/llm-client` (npm) | TypeScript (strict, ESM-only), Node 24/26, pnpm, Vitest |
| `python/` | `descoped-llm-client` (PyPI) | Python 3.11+, Astral `uv`, `httpx`, `asyncio`, `pytest`, `ruff` |
| `java/` | `io.descoped.llm:llm-client` (JPMS `io.descoped.llm.client`) | Java 25, Maven (`./mvnw`), JDK `HttpClient`, `safe-buffers`, JUnit 6 |
| `rust/` | Reserved for a later backport | — |

## Supported wire protocols (v0.1 target)

- **`openai`** — OpenAI Responses API (`/v1/responses`)
- **`openai_compatible`** — Chat Completions (`/v1/chat/completions`), Azure OpenAI deployments, and local loopback endpoints
- **`gemini`** — Google Gemini Generative Language API (`:generateContent` / `:streamGenerateContent?alt=sse`)
- **`anthropic`** — Included in the closed `ProviderKind` vocabulary (Messages API)

## License

Apache License 2.0.
