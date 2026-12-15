# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`descoped/llm-client` is a direct, zero-framework LLM client library across five languages: Rust (`descoped-llm-client`,
North Star), TypeScript (`@descoped/llm-client`), Python (`descoped-llm-client` / `descoped_llm_client`), Java
(`io.descoped.llm:llm-client`, JPMS `io.descoped.llm.client`), and Go (`github.com/descoped/llm-client/go`). It owns one
boundary: **validated parameters & credentials → vendor wire request → typed response or chunk stream**. There are no
chains, prompt templates, agent loops, memory stores, RAG pipelines, config-file loaders, or proxy/gateway servers.

**Status:** M0 (normative spec + 111-case executable Conformance TCK), M1 (Rust North Star `rust/`), and M2 (TypeScript
`ts/`, Python `python/`, Java 25 `java/`, and Go `go/`) are all implemented and hardened at 100% parity against
`tck/manifest.json`.

## Repository layout

```text
spec/v0.1.md, spec/schemas/*.schema.json   # normative v0.1 contract + Draft 2020-12 JSON schemas
tck/manifest.json, tck/verify_parity.py    # 100% parity manifest and CI gate
tck/vectors/*.json                         # Layer 1 pure conformance vectors
tck/wire/*.json, tck/server/               # Layer 2 declarative HTTP+SSE scenarios + loopback Rust server
tck/smoke-selftest/                        # loopback scenarios that self-test the opt-in live smoke runners
rust/     descoped-llm-client (crates.io)  # Rust 2024 North Star
ts/       @descoped/llm-client (npm)       # Node 24/26, pnpm, Vitest, strict ESM TS, zero runtime deps
python/   descoped-llm-client (PyPI)       # Python >=3.11, uv, httpx only, pytest, ruff + ty (import descoped_llm_client)
java/     io.descoped.llm:llm-client       # Java 25, ./mvnw, JPMS, JUnit 6, optional safe-buffers (Maven Central)
go/       github.com/descoped/llm-client/go # Go 1.26, stdlib-only (zero external runtime deps)
```

Every language builds on its own and MUST pass **100% of `tck/manifest.json`** (`tck/verify_parity.py`). When a language
disagrees with a TCK case, fix the language, not the fixture, unless `spec/v0.1.md` changes too.

## Invariants (never violate)

- **Public-repo neutrality:** this repository is public. Never include private repository names, private paths,
  internal URLs, personal data, or secrets in code, fixtures, docs, commits, or PRs. Write every implementation cleanly
  from scratch against `spec/v0.1.md`.
- **Zero framework layer & standalone config-lib independence:** no chains, prompt templates, agent loops, memory
  stores, RAG pipelines, proxy/gateway servers, or config-file/framework dependencies (no YAML/TOML/dotenv/Spring/Viper/
  Pydantic/figment in core libraries). Callers pass plain typed parameters or plain maps validated with strict
  unknown-key refusal. No backward-compatibility shims or dead code.
- **Spec & 100% TCK parity:** every language builds independently and passes **100% of `tck/manifest.json`** unchanged
  (both Layer 1 pure vectors and Layer 2 HTTP+SSE scenarios via `tck/server`).
- **Three-way separation:** `ProviderKind` (`openai` → Responses API, `openai_compatible` → Chat Completions / Azure /
  local loopback, `gemini`, `anthropic`, `openrouter`), `ProviderProfile` (validated and **secret-free**), and
  `ProviderCredential` (holds secrets, referenced via `CredentialRef` or passed explicitly). `ProviderAuthMode` is the
  secret-free projection for health/status output.
- **Closed vocabularies:** every sum type is matched exhaustively, with no default or wildcard branch (Rust `match`,
  TS `never`, Python `assert_never`, Java `sealed` + `switch` without `default`, Go exhaustive switch + canaries).
- **Fail closed:** refuse unknown parameter keys, incompatible credential kinds, duplicate tool names, unadvertised
  capabilities (before any network call), ambiguous model routes (no hidden namesake tie-breaker), Azure fields on
  non-`openai_compatible` kinds, and non-loopback `http://` base URLs.
- **Secrets:** never in string, debug, JSON, or repr output, logs, errors, or health projections (`<redacted:kind>`).
  Rust wipes secrets with `zeroize`; Java wipes private mutable byte buffers on close by default (zero JVM flags
  needed) and supports opt-in off-heap guarded native memory via optional `io.descoped.safe:safe-buffers`
  (`requires static io.descoped.safe`); Go zeros secret byte slices on close.
- **Requests & token accounting:** `model` and `max_tokens` are always caller-supplied (`min_output_tokens`: 16 for
  OpenAI Responses, 1 otherwise). Opaque `signature`, `encrypted`, and `redacted_thinking` values round-trip verbatim.
  Per-provider `TokenUsage`: OpenAI `output_tokens` already includes `reasoning_tokens` (never double-count); Gemini
  adds `candidatesTokenCount + thoughtsTokenCount`; Anthropic sums `input_tokens + cache_creation + cache_read`.
- **Streaming & SSE:** bounded WHATWG-subset SSE parser (`MAX_SSE_LINE_BYTES = 1 MiB`) + one normative `StreamAggregator`
  producing the exact same `LlmResponse` (including `FinishReason`) as `dispatch()`. Every `AggregatorError` maps to
  `LlmProviderError.parse`.
- **Egress & errors:** configurable timeouts (`connect = 30 s`, `unary_deadline = 120 s`, `awaiting_response = 600 s`,
  `stream_idle = 600 s` on raw wire bytes). `RateLimitRetry` retries only `429` (max 6 / 7 attempts, `Retry-After`
  delta-seconds or RFC 9110 HTTP-date capped at `60 s`, else deterministic `0.5 s`..`8 s` backoff, re-invoking the send
  closure, cancellable while sleeping). HTTP 3xx redirects are never followed (fail closed as `status`). Only the 6-item
  safe diagnostic header allowlist is logged. Cooperative cancellation surfaces exclusively as
  `LlmProviderError.cancelled` (in Python 3.11+, native `asyncio.CancelledError` aborts in-flight I/O cleanly and
  re-raises `asyncio.CancelledError` so `asyncio.timeout`/`wait_for`/`TaskGroup` work properly).
- **Latest stable & pinned CI:** use the latest stable versions of languages, dependencies, and toolchains; pin every
  GitHub Action by full commit SHA with a `# vX.Y.Z` comment.
- **PR workflow & owner-gated releases:** changes land on `main` through pull requests (never force-push `main`).
  Package publishing (crates.io, npm, PyPI, Maven Central, Go tags) happens only on the owner's explicit word.
  Java SNAPSHOTs go only to `maven.descoped.io` (Descoped's AWS CodeArtifact), from CI's `snapshot` job, on `main` only:
  a push, or a `workflow_dispatch` there. The job names the target on its command line
  (`-DaltSnapshotDeploymentRepository`), and `java/pom.xml` has no `<distributionManagement>` at all: that is what
  makes a release version fail to deploy there. Never add one. No AWS account ID or CodeArtifact endpoint in any
  public file (POM, workflow, deployed POM, CI log). Ask the owner before making product or packaging decisions.

## Working in this repository

- **One change, five languages, one order.** A change in behaviour goes `spec/v0.1.md` → TCK (`tck/vectors/` or
  `tck/wire/`, plus `tck/manifest.json`) → Rust North Star → TypeScript, Python, Java, Go. It is done when `just check`
  passes (111/111 in every language, or the new count), `CHANGELOG.md` has it under `Unreleased`, and the READMEs it
  touches say the same as the code.
- **This file is the one source of rules.** An Antigravity (`agy`) co-worker works in the same checkout through a
  local, untracked shim that points here instead of copying it. A rule changes here, and in the review prompt of
  `.github/workflows/claude.yml` when that prompt lists it too.
- **Sharing the checkout.** `.agents/` is the co-worker's local shim (listed in `.git/info/exclude`). Leave it, and
  any other session's uncommitted or untracked files, alone. Plans, analyses, decisions and handoffs between the two
  agents live in the owner's private dossier (see the user-level instructions), never in tracked files here.

## Commands

```sh
just check           # validate JSON schemas, TCK vectors/wire scenarios, tck/server tests, and all 5 languages (111/111 parity)
just tck-validate    # run python3 tck/verify_parity.py --manifest tck/manifest.json --repo-root .
just tck-server-test # cargo test --manifest-path tck/server/Cargo.toml --locked
just tck-rust        # cargo fmt/clippy/test on rust/ + 100% parity gate
cargo test --manifest-path rust/Cargo.toml -- tck_conformance_100_percent # run single Rust test
just tck-ts          # pnpm typecheck/build/test on ts/ + 100% parity gate
pnpm --dir ts exec vitest run -t "<name>"                                 # run single TS test
just tck-python      # uv ruff/ty/pytest on python/ + 100% parity gate
uv --directory python run pytest -k "<name>"                              # run single Python test
just tck-java        # ./java/mvnw test javadoc:javadoc + 100% parity gate
./java/mvnw -B -f java/pom.xml test -Dtest=TckConformanceTest             # run single Java test
just tck-go          # gofmt/vet/race test on go/ + 100% parity gate
go -C go test -run TestTCKConformance100Percent ./...                     # run single Go test
just smoke           # opt-in live vendor smoke tests across all 5 languages (also smoke-{rust,ts,python,java,go}; never in PR CI)
```
