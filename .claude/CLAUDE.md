# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`descoped/llm-client` is a direct, zero-framework LLM client library across five languages: Rust (`descoped-llm-client`,
North Star), TypeScript (`@descoped/llm-client`), Python (`descoped-llm-client` / `descoped_llm_client`), Java
(`io.descoped.llm:llm-client`, JPMS `io.descoped.llm.client`), and Go (`github.com/descoped/llm-client/go`). It owns one
boundary: **validated parameters & credentials → vendor wire request → typed response or chunk stream**. There are no
chains, prompt templates, memory stores, RAG pipelines, config-file loaders, or proxy/gateway servers.

**Status:** released. All five implementations pass 100% of `tck/manifest.json`. The packages are on crates.io, npm,
PyPI, Maven Central and the Go module proxy; a release publishes only the packages it changes (`RELEASING.md`), and
Java SNAPSHOT builds go to `maven.descoped.io` from CI.

## Repository layout

```text
spec/v0.3.md, spec/schemas/*.schema.json   # normative v0.3 contract + Draft 2020-12 JSON schemas
tck/manifest.json, tck/verify_parity.py    # 100% parity manifest and CI gate
tck/vectors/*.json                         # Layer 1 pure conformance vectors
tck/wire/*.json, tck/server/               # Layer 2 declarative HTTP+SSE scenarios + loopback Rust server
tck/smoke-selftest/                        # loopback scenarios that self-test the opt-in live smoke runners
docs/                                      # developer documentation (docs/guide: using the library, docs/developer: working on it), plain Markdown
site/     krantho static site                # landing page + docs/ as pages, GitHub Pages at llmc.descoped.io (pnpm, Node 26)
rust/     descoped-llm-client (crates.io)  # Rust 2024 North Star
ts/       @descoped/llm-client (npm)       # Node >=24 (CI runs 24 and 26), pnpm, Vitest, strict ESM TS, zero runtime deps
python/   descoped-llm-client (PyPI)       # Python >=3.11, uv, httpx only, pytest, ruff + ty (import descoped_llm_client)
java/     io.descoped.llm:llm-client       # Java 25 (CI runs 25 and 27), ./mvnw, JPMS, JUnit 6, optional safe-buffers (Maven Central)
otel/     OpenTelemetry observers           # optional packages beside the core: otel/README.md is the contract, vectors.json its cases
go/       github.com/descoped/llm-client/go # Go 1.26 (CI runs 1.26 and the latest), stdlib-only (zero external runtime deps)
```

The registry names are where each package is published. Every language's tests build `tck/server` with `cargo`
and run `tck/verify_parity.py` with `python3`, so a Rust toolchain and Python 3 are needed next to the language's own.

Every language builds on its own and MUST pass **100% of `tck/manifest.json`** (`tck/verify_parity.py`). When a language
disagrees with a TCK case, fix the language, not the fixture, unless `spec/v0.3.md` changes too.

## Invariants (never violate)

- **Public-repo neutrality:** this repository is open source (public or about to be): treat every tracked file and every
  commit as public. Never include private repository names, private paths,
  internal URLs, personal data, or secrets in code, fixtures, docs, commits, or PRs. Write every implementation cleanly
  from scratch against `spec/v0.3.md`.
- **Zero framework layer & standalone config-lib independence:** no chains, prompt templates, memory
  stores, RAG pipelines, proxy/gateway servers, or config-file/framework dependencies (no YAML/TOML/dotenv/Spring/Viper/
  Pydantic/figment in core libraries). Callers pass plain typed parameters or plain maps validated with strict
  unknown-key refusal. No backward-compatibility shims or dead code.
- **Spec & 100% TCK parity:** every language builds independently and passes **100% of `tck/manifest.json`** unchanged
  (both Layer 1 pure vectors and Layer 2 HTTP+SSE scenarios via `tck/server`).
- **Three-way separation:** `ProviderKind` (`openai` → Responses API, `openai_compatible` → Chat Completions / Azure /
  local loopback, `gemini`, `anthropic`, `openrouter`, `system_one` → TypeSafe's System One decision protocol),
  `ProviderProfile` (validated and **secret-free**), and
  `ProviderCredential` (holds secrets, passed explicitly when a provider is built). `ProviderAuthMode` is the
  secret-free projection for health/status output.
- **Closed vocabularies:** every sum type is matched exhaustively, with no default or wildcard branch (Rust `match`,
  TS `never`, Python `assert_never`, Java `sealed` + `switch` without `default`, Go exhaustive switch + canaries).
- **Fail closed:** refuse unknown parameter keys, incompatible credential kinds, credentials that are not printable
  ASCII, empty or duplicate tool names, unadvertised
  capabilities (before any network call), ambiguous model routes (no hidden namesake tie-breaker), Azure fields on
  non-`openai_compatible` kinds, and non-loopback `http://` base URLs.
- **Secrets:** never in string, debug, JSON, or repr output, logs, errors, or health projections (`<redacted:kind>`).
  Every concrete provider owns its own copy of the secret bytes, wipes it on close/drop, and fails closed with
  `configuration` on any later operation; closing the caller's `ProviderCredential` right after creating a provider is
  safe. Rust wipes secrets with `zeroize`; TypeScript zeros its owned `Uint8Array` on `close()` / `[Symbol.dispose]()`;
  Python zeros its owned `bytearray` on `aclose()`; Java wipes private mutable byte buffers on close by default (zero
  JVM flags needed) and supports opt-in off-heap guarded native memory via optional `io.descoped.safe:safe-buffers`
  (`requires static io.descoped.safe`); Go zeros secret byte slices on close. A key passed as an immutable string (TS,
  Python, Go, Rust, Java `String` overloads) is the caller's copy and cannot be wiped by the library.
- **Requests & token accounting:** `model` and `max_tokens` are always caller-supplied (`min_output_tokens`: 16 for
  OpenAI Responses, 1 otherwise). Opaque `signature`, `encrypted`, and `redacted_thinking` values round-trip verbatim.
  Per-provider `TokenUsage`: OpenAI `output_tokens` already includes `reasoning_tokens` (never double-count); Gemini
  adds `candidatesTokenCount + thoughtsTokenCount` for output and `promptTokenCount + toolUsePromptTokenCount` for input;
  Anthropic sums `input_tokens + cache_creation + cache_read`. `cached_tokens` and `cache_write_tokens` are both parts of
  `input_tokens`. `vendor` holds the rest of the provider's usage as received, and never reaches an observer or a limiter.
- **Facade & `list_models`:** the facade stays thin and stateless: the 8 direct vendor factories (each closes its
  temporary credential), `LlmResponse` projections (`text`, `thinking`, `tool_uses`, `to_assistant_message` verbatim,
  strict `parse_json` with no fence stripping), `Message` tool-result constructors (`tool_results` refuses an empty
  list), and one `collect_stream` helper (`push` before `on_chunk`; the stream is always closed). No tool executors,
  routers or bound-model objects. `list_models` is live over the shared egress, follows Anthropic and Gemini pagination
  (`MAX_MODEL_LIST_PAGES = 20`; a repeated or missing cursor, or exceeding the cap, fails as `parse`), fills
  `ModelInfo` only with what the provider publishes (absent = not published, never guessed), and fails closed with
  `configuration` for Gemini Vertex (`gcp_adc`) and for `ReplayProvider`; it never returns a silent empty list.
- **Streaming & SSE:** bounded WHATWG-subset SSE parser (`MAX_SSE_LINE_BYTES = 32 MiB`) + one normative `StreamAggregator`
  producing the exact same `LlmResponse` (including `FinishReason`) as `dispatch()`. Every `AggregatorError` maps to
  `LlmProviderError.parse`.
- **Egress & errors:** configurable timeouts (`connect = 30 s`, `unary_deadline = 600 s`, `awaiting_response = 600 s`,
  `stream_idle = 600 s` on raw wire bytes). Retries follow the pluggable `RetryPolicy` (spec §6.2): the default
  `RateLimitRetry` retries only a `429` rate limit (`reason: rate`; max 6 retries, a `retry-after-ms` or `Retry-After`
  delay hint up to `60 s`, a longer one stops the call, else equal-jitter `0.5 s`..`8 s` backoff with an injectable
  random source, re-invoking the send closure, cancellable while waiting); `ResilientRetry` (opt-in) also retries `transient` and `http` before a
  `2xx` head; `NoRetry` never retries. A quota `429` is never retried. Nothing is retried after a `2xx` head. An
  optional `Limiter` (shipped: `AimdLimiter`, with the pure `AimdCore`) admits each attempt. HTTP 3xx redirects are
  never followed (fail closed as `status`). Only the safe diagnostic header allowlist (spec §6.3) reaches the observer (`ClientOptions.observer`, the one telemetry hook, spec §6.5: closed,
  secret-free events; no logging beyond it). Cooperative cancellation surfaces exclusively as
  `LlmProviderError.cancelled` (in Python 3.11+, native `asyncio.CancelledError` aborts in-flight I/O cleanly and
  re-raises `asyncio.CancelledError` so `asyncio.timeout`/`wait_for`/`TaskGroup` work properly).
- **Latest stable & pinned CI:** use the latest stable versions of languages, dependencies, and toolchains; pin every
  GitHub Action by full commit SHA with a `# vX.Y.Z` comment.
- **PR workflow & owner-gated releases:** changes land on `main` through pull requests (never force-push `main`).
  Package publishing (crates.io, npm, PyPI, Maven Central, Go tags) happens only on the owner's explicit word.
  Java SNAPSHOTs go only to `maven.descoped.io` (Descoped's AWS CodeArtifact), from CI's `snapshot` job, on `main` only:
  a push, or a `workflow_dispatch` there. The job names the target on its command line
  (`-DaltSnapshotDeploymentRepository`), and `java/pom.xml` and `otel/java/pom.xml`, which carry the same version and
  are published together, have no `<distributionManagement>` at all: that is what makes a release version fail to deploy
  there. Never add one. No AWS account ID or CodeArtifact endpoint in any
  public file (POM, workflow, deployed POM, CI log). Product and packaging decisions are made from the spec and these invariants and recorded in `CHANGELOG.md`; only the publishing itself waits for the owner.

## Working in this repository

- **One change, five languages, one order.** A change in behaviour goes `spec/v0.3.md` → TCK (`tck/vectors/` or
  `tck/wire/`, plus `tck/manifest.json` and the rule's entry in `tck/rules.json`) → Rust North Star → TypeScript,
  Python, Java, Go. It is done when `just check` passes (100% of the manifest in every language), `CHANGELOG.md` has it
  under `Unreleased`, and the READMEs it touches say the same as the code. Do not write case counts into prose: they go
  stale; `tck/manifest.json` is the count.
- **Documentation and site.** `docs/` is written for developers and AI assistants who use or change the library; the
  `llm-client-docs` skill (`.claude/skills/`) is the standard for the pages and `llm-client-site` for `site/` and the
  landing page. Every statement is found in the code or run; no case counts, no llm-client version in a page, nothing
  about tools or assistants. `just site-build` builds the site and checks its links; it is not part of `just check`.
  Nothing is published until the owner says so (`PAGES_PUBLISH`).
- **Sharing the checkout.** Leave other sessions' uncommitted or untracked files alone. Plans, analyses and
  decisions are kept outside this repository, never in tracked files.

## Commands

```sh
just check           # validate JSON schemas, TCK vectors/wire scenarios, tck/server tests, and all 5 languages (100% parity)
just tck-validate    # run python3 tck/verify_parity.py --manifest tck/manifest.json --repo-root . (Draft 2020-12 validation
                     # of the manifest and wire files runs only when `jsonschema` is installed; CI requires it)
just tck-server-test # cargo test --manifest-path tck/server/Cargo.toml --locked (also tck-server-{fmt,clippy,build,run})
just tck-rust        # cargo fmt/clippy/test on rust/ + 100% parity gate
cargo test --manifest-path rust/Cargo.toml -- tck_conformance_100_percent # run single Rust test
just tck-ts          # pnpm typecheck/build/test on ts/ + 100% parity gate
pnpm --dir ts exec vitest run -t "<name>"                                 # run single TS test
just tck-python      # uv ruff/ty/pytest on python/ + 100% parity gate
uv --directory python run pytest -k "<name>"                              # run single Python test
just tck-java        # ./java/mvnw test javadoc:javadoc, then the -Psafe-buffers test pass, + 100% parity gate
./java/mvnw -B -f java/pom.xml test -Dtest=TckConformanceTest             # run single Java test
just tck-go          # gofmt/vet/race test on go/ + 100% parity gate
go -C go test -run TestTCKConformance100Percent ./...                     # run single Go test
just otel            # build and test the OpenTelemetry packages (also otel-rust, otel-ts, otel-python, otel-java, otel-go)
just smoke           # live vendor smoke tests, local only (tck/live_smoke.py; keys from env or ~/.config/llm-client/secrets)
```

`cargo … --manifest-path` run from the repository root uses the default toolchain, not `rust/rust-toolchain.toml`; run
inside `rust/` (or set `RUSTUP_TOOLCHAIN`) when the pinned version matters.
