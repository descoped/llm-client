# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`descoped/llm-client` is a direct, zero-framework LLM client library in several languages. It owns one boundary:
**configuration and credentials → vendor wire request → typed response or chunk stream**. There are no chains, prompt
templates, agent loops, memory stores, RAG pipelines, or proxy/gateway server. It still has full production
discipline: secret-free profiles kept apart from guarded credentials, strict closed types, streaming aggregation, two
kinds of timeout, bounded `429` retries, and cassette (record/replay) testing.

**Status:** repository bootstrap — no language code yet. Start by landing the normative specification (`spec/v0.1.md`),
JSON schemas, conformance fixtures (`conformance/`), and CI before implementing language packages. Do not write
implementation code until the owner asks for it.

## Planned layout (monorepo)

```text
spec/v0.1.md, spec/schemas/*.schema.json   # normative contract + JSON schemas
conformance/{config,stream-aggregator,retry,wire/{openai-responses,openai-chat,gemini}}/
ts/       @descoped/llm-client        Node 24/26, pnpm, Vitest, ESM only, strict TS
python/   descoped-llm-client (PyPI)  Python ≥3.11, Astral uv, httpx, pytest + pytest-asyncio, ruff
java/     io.descoped.llm:llm-client  Java 25, Maven (./mvnw), JPMS io.descoped.llm.client, JUnit 6, safe-buffers
rust/     reserved for a later backport (not built in v0.1)
.github/workflows/ci.yml (path-filtered per language + conformance), release.yml (owner-triggered, per ecosystem)
```

Every language builds on its own and must pass **100% of `conformance/`**. The shared JSON fixtures and wire
cassettes are the single source of behavioural truth. When a language disagrees with a fixture, fix the language, not
the fixture, unless the spec changes too.

## Invariants (never violate)

- **Public-repo neutrality:** this repository is public. Never include private repository names, private paths,
  internal URLs, personal data, or secrets in code, fixtures, docs, commits, or PRs. Write every implementation cleanly
  from scratch against the spec.
- **Zero framework layer & greenfield posture:** no chains, prompt templates, agent loops, memory stores, RAG pipelines,
  or proxy/gateway servers; no backward-compatibility shims or dead code.
- **Spec & conformance as truth:** every language builds independently and passes **100% of `conformance/`** unchanged.
  When a language disagrees with a fixture, fix the language, not the fixture, unless the spec changes too.
- **Three-way separation:** `ProviderKind` (which wire adapter: `openai` → Responses API, `openai_compatible` → Chat
  Completions/Azure/local loopback, `gemini`, `anthropic`), `ProviderProfile` (validated and **secret-free**, built
  by one strict factory that refuses unknown keys), and `ProviderCredential` (holds secrets, lives in a separate
  `CredentialStore`, and is referenced only through `CredentialRef`). `ProviderAuthMode` is the secret-free
  projection for health and status output.
- **Closed vocabularies:** every sum type is matched exhaustively, with no default or wildcard branch (TS `never`,
  Python `assert_never`, Java `sealed` + `switch` without `default`).
- **Fail closed:** refuse unknown config keys, incompatible credential kinds, unadvertised capabilities (before any
  network call), ambiguous model routes, and non-loopback `http://` base URLs.
- **Secrets:** never in string, debug, JSON, or repr output, logs, errors, or health projections (`<redacted:kind>`).
  In Java, secret bytes sit in guarded native memory (`io.descoped.safe:safe-buffers`) and are exposed only inside
  scoped callbacks.
- **Requests:** `model` and `max_tokens` are always given by the caller. An adapter never invents them.
  `min_output_tokens` is 16 for OpenAI Responses and 1 otherwise. Opaque `signature` values (Gemini
  `thoughtSignature`, Anthropic thinking signatures) are round-tripped verbatim.
- **Streaming:** adapters emit `StreamingChunk`s, and one `StreamAggregator` state machine, normative and identical in
  every language, turns them into the same `LlmResponse` that `dispatch()` returns. Every `AggregatorError` maps to
  `LlmProviderError.parse`.
- **Egress:** a unary deadline (default 120 s); for streams, a header wait plus a per-chunk idle timeout (default 60 s
  each). `RateLimitRetry` retries only `429`, at most 6 times, honours `Retry-After`, otherwise backs off
  exponentially from 0.5 s up to an 8 s ceiling. It re-invokes a send closure on each attempt and can be cancelled
  while it sleeps. Only safe diagnostic headers are logged.
- **Errors:** `LlmProviderError` is a closed union (`cancelled`, `configuration`, `capability_unsupported`,
  `context_exceeded`, `filtered`, `rate_limited`, `transient`, `upstream_timeout{phase}`, `status`, `parse`, `http`,
  `internal`). Cancellation surfaces only as `cancelled`.
- **Latest stable & pinned CI:** use the latest stable versions of languages, dependencies, and toolchains; pin every
  GitHub Action by full commit SHA with a `# vX.Y.Z` comment.
- **PR workflow & owner-gated releases:** changes land on `main` through pull requests (never force-push `main`).
  Package releases (npm, PyPI, Maven) and release tags happen only on the owner's explicit word.

## Milestones

- **M0:** normative spec (`spec/v0.1.md`), JSON schemas, shared `conformance/` fixtures, and CI skeleton.
- **M1:** TypeScript (`@descoped/llm-client`).
- **M2:** Python 3.11+ (`descoped-llm-client`).
- **M3:** Java 25 (`io.descoped.llm:llm-client`).
- **M4:** publishing (npm, PyPI, Maven).

Ask the owner before making product or packaging decisions (publishing destination, optional v0.1 adapters, import names).

## Commands

None yet. When each language lands, its commands follow the plan: `pnpm` + Vitest in `ts/`; `uv run pytest`,
`uv run ruff check`, and a type checker in `python/`; `./mvnw verify javadoc:javadoc` (`-Xlint:all -Werror`) in
`java/`. Update this section with real commands, including how to run a single test, once they exist.
