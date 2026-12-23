---
title: CI, smoke tests and releases
description: >-
  GitHub Actions CI matrices, code analysis, opt-in live vendor smoke tests, site builds, and release packaging.
order: 6
---

# CI, smoke tests and releases

This page covers the GitHub Actions workflows, dependency update policy, opt-in live vendor smoke tests, and release
packaging coordinates. For conformance test mechanics, see [Conformance suite](tck.md). For making contract changes
across every implementation, see [Changing behaviour](changing-behaviour.md).

## Continuous integration

The main workflow in `.github/workflows/ci.yml` runs on manual dispatch and on pushes or pull requests targeting `main`
that touch `spec/schemas/**`, `tck/**`, `rust/**`, `ts/**`, `python/**`, `java/**`, `go/**`, `otel/**`, or
`.github/workflows/ci.yml`, excluding Markdown files (`!**/*.md`) except `spec/v0.3.md` (mapped to its cases by
`tck/rules.json`), `rust/README.md`, `ts/README.md`, and `python/README.md` (read directly by their quickstart tests).
Changes limited to other Markdown files, `docs/**`, `site/**`, `.github/renovate.json`, or `justfile` skip `ci.yml`
completely.

The `changes` job inspects the diff and enables only affected targets. A single-language change (or an edit to
`rust/README.md`, `ts/README.md`, or `python/README.md`) runs that language's matrix alone, and a change to
`spec/v0.3.md` runs `tck` alone. Changes to `spec/schemas/**`, `tck/**` (except `*.md`), `.github/workflows/ci.yml`, or
manual dispatch enable `tck` and every implementation. Each OpenTelemetry package under `otel/` has its own job
triggered by changes to that package, its client, or `otel/vectors.json`.

Pull requests diff against their base branch. Pushes to `main` diff from the head commit of the last successful
`ci.yml` run on `main`, re-testing commits from cancelled or failed runs; if no prior successful commit is found, every
target runs. When enabled, the `tck` job validates Draft 2020-12 JSON schemas, TCK vectors, wire scenarios, and
`tck/manifest.json` with `tck/verify_parity.py --require-jsonschema`, and runs `cargo fmt --check`,
`cargo clippy --all-targets -- -D warnings`, and `cargo test --locked` on `tck/server`.

Per-language jobs run after `changes` (and `tck` when enabled). Each job checks formatting, linting, types, and unit
plus conformance tests, and verifies its `tck-report-<lang>.json` against `tck/manifest.json`.

| Language | Toolchain matrix in `ci.yml` | Verification steps |
|---|---|---|
| Rust | Pinned `1.100.1` (`rust/rust-toolchain.toml`, edition 2024, MSRV `1.100`) | `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --locked` |
| TypeScript | Node `24` (floor) and `26` (latest LTS), `pnpm` 12 | `pnpm install --frozen-lockfile`, `typecheck`, `build`, `test` |
| Python | Python `3.11` (floor), `3.12`, `3.13`, `3.14`, `3.15`, `uv` | `uv sync --frozen`, `ruff check`, `ruff format --check`, `ty check`, `pytest` |
| Java | Temurin JDK `25` (build release) and `27` (latest) | `./mvnw -B test javadoc:javadoc`, `./mvnw -B -Psafe-buffers test` |
| Go | `go/go.mod` floor (`1.26`) and `stable` (latest) | `gofmt -l go`, `go vet ./...`, `go test -race -count=1 ./...` |

Every language suite includes a loopback smoke self-test that starts `tck/server` with
`tck/smoke-selftest/smoke-scenarios.json`. The self-test runs the smoke checks against every target shape
(`smoke/openai`, `smoke/gemini`, `smoke/anthropic`, `smoke/openrouter`, `smoke/azure`, `smoke/compat`, and
`smoke/system_one`) and verifies captured wire traffic. `smoke/openrouter`, `smoke/azure`, and `smoke/compat` run only
the core checks, not edge checks, and `smoke/system_one` runs only `decisions`.
Like the live smoke tests, the self-test runs locally under `just check` and is skipped when `CI` is set.

On pushes or manual runs on `main` where `java` is enabled, the `snapshot` job runs once all enabled checks succeed. It
verifies a `-SNAPSHOT` version in `java/pom.xml`, obtains a 15-minute OIDC CodeArtifact token, and deploys to
`maven.descoped.io` with `credentialScope=strict` and `deployAtEnd=true`. Pull requests never run this job.

## Quality gate

`.github/workflows/quality-gate.yml` runs manually via `workflow_dispatch` only, never on pushes, pull requests or a
schedule: `gh workflow run quality-gate.yml --ref <branch>`. It holds the checks that are too heavy for `ci.yml` and are
run when quality is judged as a whole, such as before a release. They live in `gate/`, outside the paths that start
`ci.yml`, and are not part of `just check`.

The load check (`just gate-load`, [`gate/load/README.md`](../../gate/load/README.md)) has one client program per
language make the same calls to a loopback server, hundreds at once, over HTTP/2 and HTTP/1.1. The server drops
connections, and the clients close and cancel streams. Every call must end the same way in all five languages and
arrive exactly once, and no request may stay open.

## Code scanning (CodeQL)

`.github/workflows/codeql.yml` replaces GitHub's default setup so documentation, site, and non-code changes do not
trigger code scanning. Pushes and pull requests start CodeQL only when workflow or language source paths change (never
for Markdown files, `docs/**`, `site/**`, or TCK JSON vectors) and analyze only affected languages. Pushes to `main`
diff from the head commit of the last successful CodeQL run, matching `ci.yml`. The weekly schedule and manual dispatch
scan all six targets (`actions`, `go`, `java-kotlin`, `javascript-typescript`, `python`, `rust`), including scripts
under `site/**` and `.claude/**`.

## Code analysis (SonarCloud)

`.github/workflows/sonar.yml` runs manually via `workflow_dispatch` only, never on pushes or pull requests:
`gh workflow run sonar.yml --ref <branch>`. Each language maps to a public SonarCloud project in the `descoped`
organization, configured in `.sonar/<language>.properties`:

| Project | Scope |
|---|---|
| `descoped_llm-client_rust` | `rust/`, `otel/rust/`, and TCK loopback server `tck/server/` |
| `descoped_llm-client_typescript` | `ts/` and `otel/ts/` |
| `descoped_llm-client_python` | `python/`, `otel/python/`, and TCK scripts `tck/*.py` |
| `descoped_llm-client_java` | `java/` and `otel/java/` |
| `descoped_llm-client_go` | `go/` and `otel/go/` |

Each project separates main sources from tests and mirrors the package manifests' language versions:
`sonar.python.version` lists 3.11–3.15, `sonar.java.source` is 25 with JDK 25 as `sonar.java.jdkHome`, TypeScript reads
both `tsconfig.json` files, and Go reads each `go.mod`.

All five languages run in parallel, each with a coverage job and a scan job. The coverage job runs the library and
OpenTelemetry tests on the newest toolchain from `ci.yml`: `cargo llvm-cov` for Rust (including `tck/server`), Vitest v8
coverage for TypeScript, `pytest-cov` for Python, JaCoCo via the Maven `coverage` profile for Java, and
`go test -coverprofile` for Go. The Rust job also emits Clippy JSON reports per crate using the pinned toolchain so
SonarCloud imports them directly.

Each scan job (`.github/workflows/sonar-scan.yml`) depends only on its coverage job. First,
`.github/scripts/sonar-project.sh` ensures the project exists with `main` as its default branch (avoiding SonarCloud's
`master` default) and sets the new-code window to 30 days (`NEW_CODE_DAYS`) so quality gates compute without project
versioning. It then invokes the scanner from the repository root with `-Dproject.settings=.sonar/<language>.properties`.

Runs on `main` establish the baseline; runs on other branches scan as the open pull request when present, or as a branch
otherwise. The workflow never fails on quality gates: `.github/scripts/sonar-issues.py` waits for SonarCloud processing,
applies the language's triage file, and writes the quality gate status and remaining open issues (sorted by severity)
under a per-language heading in the job summary.

Valid findings are fixed directly in code with minimal targeted changes, including recommendations for newer language
APIs. Rules are never suppressed or accepted as won't-fix. Proven false positives—where the warned defect is
structurally impossible (spec-mandated constructs, resources intentionally returned open, or distinct constants sharing
a literal)—are recorded in `.sonar/<language>-triage.json`, one entry per issue:

```json
{"key": "<issue key>", "rule": "<rule>", "file": "<path>", "resolution": "falsepositive", "reason": "<one line>"}
```

Each scan marks matching open issues as false positives with the recorded reason as a comment. It rejects any other
resolution or mismatched rule or file path so stale entries cannot resolve unrelated issues. Marking requires the token
user to hold `Administer Issues` permission; without it, the job logs a warning and still emits the issue table.

Not finished: SonarCloud's Java analyser (SonarJava 9.0) silently drops files using multi-pattern case labels
(`case A _, B _ ->`, Java 22), omitting their metrics and findings. The Java code stays unchanged; upstream sonar-java
commit `4f92809a62` ("add support for multiple case patterns") resolves this in the next SonarJava release.

## Dependency updates

`.github/renovate.json` schedules weekly updates before 06:00 Monday (`Europe/Oslo`) and holds each version update for a
three-day `minimumReleaseAge` soak. Digest updates, pin updates, and `@krantho/**` site packages are exempt from the
soak.

Non-major library updates across every implementation arrive in one grouped pull request (`non-major dependencies`).
GitHub Actions stay in a separate pull request (`GitHub Actions`) pinned by full commit SHA.

Renovate does not bump language floor versions (`java-jdk` is disabled, and `typescript` stays on `<7`). Lockfile
maintenance runs on the first of each month and auto-merges once CI passes. The three-day soak does not apply to
lockfile maintenance because package managers resolve transitive dependencies directly (disabled explicitly in the npm
preset).

## Live vendor smoke tests

Live vendor smoke tests call real vendor endpoints using caller-supplied credentials. `tck/live_smoke.py` runs locally
only and refuses to start when `CI` or `GITHUB_ACTIONS` is set. `just smoke` runs all configured vendors across all five
languages; pass vendor or language filters to narrow the run, or `--dry-run` to preview planned targets and maximum paid
call counts without making requests.

```sh
just smoke --dry-run
just smoke anthropic --lang rust,ts
just smoke-go anthropic
```

`--models` sweeps one vendor across multiple models, writing cassettes under `target/live-smoke/<model>/` (slashes in
model IDs such as OpenRouter names create nested directories) and continuing past individual model failures. Because
every language emits identical canonical requests, running one language is sufficient to probe model behaviour:

```sh
just smoke openai --lang rust --models gpt-6-luna,gpt-5.4-mini
```

A target runs when all required variables are set in the environment or in single-value files under
`~/.config/llm-client/secrets` (overridable via `LLM_CLIENT_SECRETS_DIR`). The runner skips any target whose secret file
is group- or world-readable, and skips unconfigured targets while printing the missing variable names.

| Target | Required (variable or file) | Optional (variable or file) |
|---|---|---|
| `openai` | `OPENAI_API_KEY` or `openai-api-key` | `SMOKE_OPENAI_MODEL` or `openai-model`, `SMOKE_OPENAI_BASE_URL` or `openai-base-url` |
| `gemini` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) or `gemini-api-key` | `SMOKE_GEMINI_MODEL` or `gemini-model`, `SMOKE_GEMINI_BASE_URL` or `gemini-base-url` |
| `anthropic` | `ANTHROPIC_API_KEY` or `anthropic-api-key` | `SMOKE_ANTHROPIC_MODEL` or `anthropic-model`, `SMOKE_ANTHROPIC_BASE_URL` or `anthropic-base-url` |
| `openrouter` | `OPENROUTER_API_KEY` or `openrouter-api-key` | `SMOKE_OPENROUTER_MODEL` or `openrouter-model`, `SMOKE_OPENROUTER_BASE_URL` or `openrouter-base-url` |
| `azure` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT` (or `azure-openai-api-key`, `azure-openai-endpoint`, `azure-openai-deployment`) | `SMOKE_AZURE_MODEL` or `azure-model`, `SMOKE_AZURE_API_VERSION` or `azure-api-version` |
| `compat` | `SMOKE_COMPAT_BASE_URL` or `compat-base-url`, `SMOKE_COMPAT_MODEL` or `compat-model` | `SMOKE_COMPAT_API_KEY` or `compat-api-key`, `SMOKE_COMPAT_EMBEDDING_MODEL` or `compat-embedding-model`, `SMOKE_COMPAT_TRANSCRIPTION_MODEL` or `compat-transcription-model`, `SMOKE_COMPAT_SPEECH_MODEL` or `compat-speech-model` |
| `system_one` | `SMOKE_SYSTEM_ONE_BASE_URL` or `system-one-base-url`, `SMOKE_SYSTEM_ONE_MODEL` or `system-one-model` | `SMOKE_SYSTEM_ONE_API_KEY` or `system-one-api-key` |

Each configured target except `system_one` runs these core checks in order:

1. `unary_text`: unary dispatch verifying non-empty `model_id`, non-empty text, positive token counts, and a normal
   finish reason (`end_turn`, `max_tokens`, or `stop_sequence`).
2. `stream_text`: streaming dispatch fed through `StreamAggregator`, verifying at least one text delta chunk and a
   complete finalized response.
3. `tool_roundtrip`: prompts for a `get_weather` tool call on turn 1 with tool choice `auto` (Claude Opus 5.5, Sonnet
   5.5, and Fable 5.2 reject forced tool choice), then replies on turn 2 with a `ToolResult` and tool choice `none`. A
   turn-1 failure with no tool call indicates the model answered in plain text (common on small local `compat` models)
   rather than a client defect.
4. `structured_output`: JSON Schema response format (`smoke_answer`) verifying valid JSON with `ok: true` and
   `answer: 42`.
5. `prompt_cache`: for `anthropic` (where `prompt_caching` alters wire requests), `openai`, and `gemini` (which cache
   long prompts automatically), sends the same ~1,800–3,400-token prompt twice with `prompt_caching`. Verifies
   `cached_tokens <= input_tokens` on the second reply, and `cached_tokens > 0` on `anthropic`. Because `openai` and
   `gemini` cache best-effort and Gemini's minimum cache length varies per model, zero cached reads on those two
   providers report `not_cached` instead of failing.
6. `list_models`: live model listing verifying non-empty IDs and, on `anthropic`, `gemini`, and `openrouter`, at least
   one published context window.

`compat` additionally runs lightweight `embeddings`, `transcription`, `speech`, and `speech_stream` checks whenever the
corresponding model variable is set: semantically similar texts yield closer vectors, audio transcribes to text, and
text synthesizes to WAV and streamed PCM. Token counts, oversized-input rejection, and word timestamps are skipped
because local servers often omit them.

`system_one` is a server of one's own that speaks the System One decision protocol, such as Ollama. It has no chat, so
it runs only the first call of the `decisions` check, and token counts may be absent.

`anthropic`, `openai`, `gemini`, and `openrouter` then run the edge checks covering each adapter-mapped feature
(`openrouter` omits `prompt_cache`):

| Check | What it verifies |
| --- | --- |
| `unicode` | Multi-script text, emoji, quotes, and backslashes round-trip intact. |
| `reasoning` | Each reasoning effort from `none` to `high` (one call each); `none` returns no thinking (`gemini` rejects it in preflight). |
| `max_tokens` | Output capped at `min_output_tokens` (1, or 16 on `openai` and `openrouter`) ends with finish reason `max_tokens`. |
| `sampling` | `temperature`, `top_p`, and `top_k` (one call each); preflight rejects `top_k` on `openai` and all three on `anthropic`. |
| `structured_reasoning` | JSON Schema output combined with `low` reasoning effort. |
| `tool_choice_required` | Tool choice `required` returns a tool call. |
| `tool_choice_named` | Named tool choice forces the specified tool even when the prompt asks for another. |
| `parallel_tools` | Two tool calls in one turn, answered in one message with one success and one error `ToolResult`. |
| `stream_tool` | Tool call arguments delivered as streamed deltas. |
| `tool_loop` | Streamed multi-turn loop over `tck/smoke-tools.json` covering `$ref` schemas, nullable objects, enums, arrays, hyphenated names, zero-argument tools, and error results. |
| `media_input` | Single message carrying inline PNG and PDF payloads (`tck/smoke-media.json`): response identifies the image color and PDF code word. |
| `tool_media` | Tool result returning an inline PNG with no text: response identifies its color. |
| `web_search` | Streamed provider web search alongside a user tool: every citation has a URL and valid text span, followed by a full-history second turn. |
| `web_fetch` | Provider fetches `https://example.com` and quotes its heading (not supported on `openai`). |
| `code_execution` | Streamed provider code execution returning printed output, followed by a second turn reusing the same container (not supported on `openrouter`). |
| `computer_use` | Streamed provider computer-use screenshot request, followed by returning the PNG screenshot so the model identifies its color (not supported on `openrouter`). |
| `mcp` | Provider discovers and invokes tools on a public MCP server (`https://developers.openai.com/mcp`, unauthenticated), returning a `provider_tool` block and text, then continues for a second turn (not supported on `openrouter`). |
| `tool_search` | Three deferred tools behind provider tool search: model locates and invokes the weather tool, followed by a tool-result second turn (`anthropic` and `openai` only). |
| `thinking_replay` | Streamed reasoning (signed thinking, encrypted on `openai` and `openrouter`, or signed tool call on `gemini`) replayed verbatim with a tool result. |
| `cancel_stream` | Cancelling after the first text delta terminates the stream with `cancelled`. |
| `embeddings` | Semantically similar texts produce closer vectors than an unrelated text with token usage reported; oversized input fails with `context_exceeded` (not supported on `anthropic`). |
| `transcription` | Short audio sample (`tck/smoke-media.json`) transcribes to text with word timestamps and speaker diarization where supported (timestamps and speakers absent on `openai`; not supported on `anthropic`). |
| `image` | Text-to-image generates a JPEG, and image editing modifies that image from a second prompt (not supported on `anthropic`). |
| `speech` | Text sample (`tck/smoke-media.json`) synthesizes to WAV audio (not supported on `openai` or `anthropic`). |
| `speech_stream` | Same text sample streams as raw PCM audio chunks followed by a final done chunk (where `speech` runs). |
| `decisions` | A yes/no, a choice, and a score question about one text come back answered in question order: the complaint is more likely than not, the pick is the most probable option, the score is on its scale, and token usage is reported. An unknown model fails with `status`, and `openai` also answers about a JSON state (not supported on `anthropic` or `gemini`). |
| `error_unknown_model`, `error_bad_key` | Vendor rejections surface as status `404` (`400` on `openrouter`) and `401` (`400` for invalid key on `gemini`). |

Models may reject specific request features with HTTP `400` (Opus 5.5 and Fable 5.2 reject `reasoning: none`; those
two and Sonnet 5.5 reject forced tool choice; OpenAI reasoning models
reject sampling parameters and some reasoning levels, while non-reasoning models reject all reasoning levels and
`structured_reasoning`; Gemini Pro models reject `reasoning: minimal`), and OpenRouter returns `404` for image inputs
on text-only models. Those checks record `refused_by_model` (or list the rejected parameter in `reasoning`/`sampling`
output) instead of failing, since the client followed the specification. Similarly, OpenAI models that skip reasoning
on `thinking_replay` turn 1 report `not_reasoned` and replay without it, uncached reads report `not_cached`, and
uncited `web_search` replies report `not_cited`; all skipped or refused items appear in the final summary.

`--dry-run` prints the most paid calls a run can make; the edge checks make most of them. Refusals and error checks are
unbilled, while provider search tools incur separate vendor fees. Targets halt on their first failure and are skipped in
subsequent languages so a bad key or retired model costs only one call (pass `--keep-going` to run all languages
regardless). The run ends with a per-language summary of targets, token usage, and cross-language cassette agreement.

Every target runs with [`ResilientRetry`](../guide/retries-and-timeouts.md) and an observer printing one line per HTTP
attempt and one per call:

```text
[smoke] attempt target=gemini attempt=1 status=503 duration_ms=812 delay_ms=415 source=backoff
[smoke] call target=gemini operation=dispatch outcome=ok attempts=2 duration_ms=4120
```

An attempt's `status` is `none` when no response head arrives; `delay_ms` and `source` appear only on retried attempts.
The summary reports median and maximum call latencies, attempt status counts, retry counts, and total backoff time. A
call that hits `unary_deadline` (600 s) appears with a ~600 s max latency and a `none` attempt status.

Every passing target except `system_one` writes a cassette of its unary replies to
`target/live-smoke/<language>-<target>.json` via `RecordingProvider` at zero extra call cost. A cassette does not record
decisions. Cassettes contain only request digests and `LlmResponse` values—no headers,
credentials, or hosts. The runner compares fixed-input request digests (every entry except tool turn 2, which embeds the
vendor's call ID) across languages to verify identical canonical serialization.

Default models (used when no override is set) match across all languages: `gpt-6-luna` (`openai`),
`gemini-3.5-flash-lite` (`gemini`), `claude-haiku-5-5` (`anthropic`), `openai/gpt-6-luna` (`openrouter`), the deployment
name (`azure`), and API version `2025-04-01-preview` (`azure`). The `decisions` check uses `gpt-6-luna` on `openai` and
`~typesafe/jev-latest` on `openrouter`.

## Live load probe

While smoke tests issue one call at a time, `tck/live_load.py` (`just load`) measures vendor behaviour under concurrent
load on a shared provider. Each round launches a pool of concurrent callers running small calls with `ResilientRetry`,
first without and then with an `AimdLimiter`. The probe runs in Rust only (`rust/tests/live_load.rs`) because it
measures vendor and limiter behaviour rather than language parity; like smoke tests, it runs locally only and reads
credentials from the same locations.

```sh
just load gemini --model gemini-3.5-flash-lite --callers 10,20,50 --calls 3
just load gemini --model gemini-3.7-flash --callers 20,50 --repeats 3
just load anthropic --callers 10 --limiter aimd --stream
```

Because vendor capacity fluctuates over time, single rounds with and without a limiter can diverge due to transient
capacity shifts. `--repeats` runs each concurrency level multiple times, alternating which limiter setting runs first so
both observe comparable vendor conditions. `--stream` switches calls to streaming mode, governed by `stream_idle` rather
than `unary_deadline`, and additionally reports time to first output chunk.

Each round prints one summary line with its mode (`unary` or `stream`) and repeat index: completed vs. started calls,
succeeded calls, error counts by kind (including timeout phase), HTTP status counts, retry counts and backoff totals,
p50/p90/max latencies for calls, attempts, and limiter queue waits, and the final concurrency limit. Before starting,
the probe prints total planned calls and the maximum HTTP attempts including retries.

## Documentation site

`.github/workflows/pages.yml` runs on pushes and pull requests to `main` touching `docs/**`, `site/**`, or
`.github/workflows/pages.yml`, and on pull requests that touch another file the pages link to (`spec/**`, the Markdown
of `otel/`, `tck/README.md`, `CHANGELOG.md`, `RELEASING.md`). It installs `site/` with `pnpm` on Node 26 using full git
history, builds the static output for `https://llmc.descoped.io`, and runs `pnpm run check-links` so broken links fail
the job.

On non-pull-request runs on `main`, the `deploy` job publishes `site/out` to GitHub Pages when the repository variable
`PAGES_PUBLISH` is `true`. Locally, run `just site-dev` for a development server or `just site-build` to build and check
links.

## Releases and packaging

Public releases are triggered manually by the owner from `main` using the release workflows documented in
[`RELEASING.md`](../../RELEASING.md). Every release shares one `v<version>` tag across all client packages (supporting
six languages) and OpenTelemetry packages under `otel/`, bumping all manifests to that version while publishing only the
packages changed. The `Published:` line in the version's `CHANGELOG.md` section lists the release set, and each workflow
rejects unlisted packages via `.github/scripts/check-release.sh` (`just release-check <version>`). Unchanged packages
skip that version on their registry; every workflow accepts `dry_run=true` to verify packaging, signing, and metadata
without publishing or pushing tags.

| Language | Package or module coordinate | Release workflow | Registry target |
|---|---|---|---|
| Rust | [`descoped-llm-client`](https://crates.io/crates/descoped-llm-client) (library `descoped_llm_client`) | `.github/workflows/publish-rust.yml` | crates.io (environment `crates-io`, OIDC trusted publishing) |
| TypeScript | [`@descoped/llm-client`](https://www.npmjs.com/package/@descoped/llm-client) | `.github/workflows/publish-ts.yml` | npm (environment `npm`, `--provenance`, OIDC trusted publishing) |
| Python | [`descoped-llm-client`](https://pypi.org/project/descoped-llm-client/) (import `descoped_llm_client`) | `.github/workflows/publish-python.yml` | PyPI (environment `pypi`, OIDC trusted publishing, PEP 740 attestations) |
| Java / Kotlin | [`io.descoped.llm:llm-client`](https://central.sonatype.com/artifact/io.descoped.llm/llm-client) (module `io.descoped.llm.client`) | `.github/workflows/release.yml` | Maven Central (and SNAPSHOTs on `https://maven.descoped.io/` from `main`) |
| Go | [`github.com/descoped/llm-client/go`](https://pkg.go.dev/github.com/descoped/llm-client/go) | `.github/workflows/publish-go.yml` | Go module proxy via tag `go/v<version>` (environment `go`) |
| Rust OpenTelemetry | `descoped-llm-client-otel` | `.github/workflows/publish-otel-rust.yml` | crates.io (environment `crates-io`, OIDC trusted publishing) |
| TypeScript OpenTelemetry | `@descoped/llm-client-otel` | `.github/workflows/publish-otel-ts.yml` | npm (environment `npm`, `--provenance`, OIDC trusted publishing) |
| Python OpenTelemetry | `descoped-llm-client-otel` | `.github/workflows/publish-otel-python.yml` | PyPI (environment `pypi`, OIDC trusted publishing, PEP 740 attestations) |
| Java OpenTelemetry | `io.descoped.llm:llm-client-otel` | `.github/workflows/release.yml` | Maven Central (separate bundle) |
| Go OpenTelemetry | `github.com/descoped/llm-client/otel/go` | `.github/workflows/publish-otel-go.yml` | Go module proxy via tag `otel/go/v<version>` (environment `go`) |

`release.yml` builds `java/` and `otel/java/` on Temurin JDK 25 with the `central` and `sign` profiles as separate
bundles, validates each signed bundle with `.github/scripts/check-central-bundle.sh` and `keys.openpgp.org`, uploads via
the Central Portal publisher API (`step=central`), and creates the GitHub release from `CHANGELOG.md` once
`repo1.maven.org` serves the POMs (`step=github-release`).

`publish-rust.yml`, `publish-ts.yml`, and their OpenTelemetry counterparts build and pack in an isolated job with no
registry environment or `id-token`, then publish from a second job that compiles nothing and runs no dependency code
(`cargo publish --no-verify` from the verified commit, `npm publish` of the packed tarball). `publish-python.yml`
likewise uploads the wheel and sdist built in its `build` job. See [Getting started](../guide/getting-started.md) for
install commands across all languages.
