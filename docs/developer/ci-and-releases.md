---
title: CI, smoke tests and releases
description: >-
  Continuous integration matrices, opt-in live vendor smoke tests, documentation site builds and release packaging.
order: 6
---

# CI, smoke tests and releases

This page covers the GitHub Actions workflows, dependency update policy, opt-in live vendor smoke tests, and release
packaging coordinates. For conformance test mechanics, see [Conformance suite](tck.md). For making contract changes
across all five implementations, see [Changing behaviour](changing-behaviour.md).

## Continuous integration

The main workflow in `.github/workflows/ci.yml` runs on manual dispatch, and on pushes or pull requests targeting `main`
that touch `spec/schemas/**`, `tck/**`, `rust/**`, `ts/**`, `python/**`, `java/**`, `go/**`, `otel/**`, or
`.github/workflows/ci.yml`, excluding Markdown files (`!**/*.md`) except `ts/README.md` and `python/README.md` (whose
quickstart tests parse those README files directly). Changes limited to other Markdown files, `docs/**`, `site/**`,
`.github/renovate.json`, or `justfile` skip `ci.yml` completely.

The `changes` job inspects the diff and enables only affected targets: a single-language code change (or an edit to
`ts/README.md` or `python/README.md`) runs that language's matrix alone, while changes to `spec/schemas/**`, `tck/**`
(except `*.md`), `.github/workflows/ci.yml`, or manual dispatch enable `tck` and all five implementations. Each
OpenTelemetry package in `otel/` has a job of its own, which runs when that package, its client, or the shared
`otel/vectors.json` changes. A pull
request diffs against its base. A push to `main` diffs from the head commit of the last successful `ci.yml` run on
`main`, so the commits of a run that was cancelled (a newer push replaces a pending run) or that failed are tested
again until a run covering them succeeds; when that commit cannot be found, every target runs. When
enabled, the `tck` job validates Draft 2020-12 JSON schemas, TCK vectors, wire scenarios, and `tck/manifest.json` with
`tck/verify_parity.py --require-jsonschema`, and runs `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`,
and `cargo test --locked` on `tck/server`.

Five per-language jobs run after `changes` (and `tck` when `tck` is enabled). Each job checks formatting, linting,
types, and unit plus conformance tests, and verifies its `tck-report-<lang>.json` against `tck/manifest.json`.

| Language | Toolchain matrix in `ci.yml` | Verification steps |
|---|---|---|
| Rust | Pinned `1.100.1` (`rust/rust-toolchain.toml`, edition 2024, MSRV `1.100`) | `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --locked` |
| TypeScript | Node `24` (floor) and `26` (latest LTS), `pnpm` 12 | `pnpm install --frozen-lockfile`, `typecheck`, `build`, `test` |
| Python | Python `3.11` (floor), `3.12`, `3.13`, `3.14`, `3.15`, `uv` | `uv sync --frozen`, `ruff check`, `ruff format --check`, `ty check`, `pytest` |
| Java | Temurin JDK `25` (build release) and `27` (latest) | `./mvnw -B test javadoc:javadoc`, `./mvnw -B -Psafe-buffers test` |
| Go | `go/go.mod` floor (`1.26`) and `stable` (latest) | `gofmt -l go`, `go vet ./...`, `go test -race -count=1 ./...` |

Every language suite includes a loopback smoke self-test that starts `tck/server` with
`tck/smoke-selftest/smoke-scenarios.json`. The self-test runs the same smoke checks against all six target shapes
(`smoke/openai`, `smoke/gemini`, `smoke/anthropic`, `smoke/openrouter`, `smoke/azure`, and `smoke/compat`) and verifies
captured wire traffic. `smoke/openrouter`, `smoke/azure` and `smoke/compat` hold only the shared checks, not the edge
checks. Like the live smoke tests, it runs only on a developer machine (`just check`): every language skips it when `CI`
is set.

On pushes or manual runs on `main` where `java` is enabled, the `snapshot` job runs once all enabled checks succeed. It
checks for a `-SNAPSHOT` version in `java/pom.xml`, obtains a 15-minute OIDC CodeArtifact token, and deploys to
`maven.descoped.io` with `credentialScope=strict` and `deployAtEnd=true`. Pull requests never run this job.

## Code scanning (CodeQL)

`.github/workflows/codeql.yml` replaces GitHub's default setup so documentation, site, and non-code changes do not
trigger code scanning. Pushes and pull requests only start CodeQL when workflow or language source paths change (never
for Markdown files, `docs/**`, `site/**`, or TCK JSON vectors) and analyze only the affected language(s), a push to
`main` diffing from the head commit of the last successful CodeQL run on `main` as `ci.yml` does. The weekly
schedule and manual dispatch scan all six targets (`actions`, `go`, `java-kotlin`, `javascript-typescript`, `python`,
`rust`), including scripts under `site/**` and `.claude/**`.

## Code analysis (SonarCloud)

`.github/workflows/sonar.yml` is started by hand only, never by a push or a pull request:
`gh workflow run sonar.yml --ref <branch>`. Each language is its own public SonarCloud project in the organization
`descoped`, set up in `.sonar/<language>.properties`:

| Project | Holds |
|---|---|
| `descoped_llm-client_rust` | `rust/`, `otel/rust/` and the TCK's loopback server `tck/server/` |
| `descoped_llm-client_typescript` | `ts/` and `otel/ts/` |
| `descoped_llm-client_python` | `python/`, `otel/python/` and the TCK's scripts `tck/*.py` |
| `descoped_llm-client_java` | `java/` and `otel/java/` |
| `descoped_llm-client_go` | `go/` and `otel/go/` |

Each project keeps sources and tests apart, and each settings file names the language version the analysis assumes,
taken from the packages' own manifests: `sonar.python.version` lists 3.11 to 3.15, `sonar.java.source` is 25 with the
JDK 25 as `sonar.java.jdkHome`, the TypeScript analysis reads the two packages' `tsconfig.json`, and the Go analysis
reads the `go` directive of each `go.mod`.

Every language has two jobs, and the five languages run side by side. Its coverage job runs the tests of the library and
its OpenTelemetry package with coverage, on the newest version `ci.yml` runs: `cargo llvm-cov` for Rust (and
`tck/server`), vitest's v8 coverage for TypeScript, `pytest-cov` for Python, JaCoCo through the Maven profile `coverage`
for Java, and `go test -coverprofile` for Go. The Rust job also writes clippy's JSON report for each crate, with the
crate's pinned toolchain, since the analysis imports clippy's findings rather than running it. Its scan job
(`.github/workflows/sonar-scan.yml`) waits for that coverage job only. It first runs `.github/scripts/sonar-project.sh`,
which creates the project if it does not exist and names its main branch `main` (SonarCloud names it `master`, and
cannot rename it once a branch named `main` has been analysed), and sets its new code to the last 30 days
(`NEW_CODE_DAYS` in the script's environment changes it), without which SonarCloud computes no quality gate (its
default, the previous version, needs a project version that this analysis does not set). It then runs the scanner from
the repository root with `-Dproject.settings=.sonar/<language>.properties`. A run on `main` is the baseline; a run on
another branch with an open pull request is analysed as that pull request, and one without as a branch. The run never
fails on the quality gate: `.github/scripts/sonar-issues.py` waits for SonarCloud to process the analysis, applies the
language's triage file, and writes the quality gate status and the issues still open, most severe first, under a heading
that names the language, to the run's summary.

Every finding is fixed in the code, one at a time, with the smallest change that removes it where it stands; one that
recommends a newer language feature or API is always fixed. Nothing is accepted and no rule is ignored. The only
finding left in the code is a false positive: what the rule warns of cannot happen there, and the code shows why (the
specification requires the construct and handles the case the rule fears, a resource is returned open to its caller,
or a repeated literal names different things). It goes into `.sonar/<language>-triage.json` with that proof, one entry
per issue:

```json
{"key": "<issue key>", "rule": "<rule>", "file": "<path>", "resolution": "falsepositive", "reason": "<one line>"}
```

On each run the scan job marks every listed issue that is still open as a false positive and adds the reason as its
comment. It refuses any other resolution, and an entry whose rule or file differs from the open issue's, so a stale
entry never marks another issue. Marking an issue needs the token's user to hold "Administer Issues" on the project;
without it the run says so and still writes the table.

Not finished: SonarCloud's Java analyser (SonarJava 9.0) drops, without a log line, every file with a case label that
matches several patterns (`case A _, B _ ->`, Java 22), so those files have no measures and no findings. The Java code
is right as it is and stays so; SonarJava's fix (sonar-java commit `4f92809a62`, "add support for multiple case
patterns") is merged upstream and ships with its next release. Once SonarCloud runs it, the Java scan's log reports a
full analysis of every main and test file.

## Dependency updates

`.github/renovate.json` schedules weekly updates before 06:00 Monday (`Europe/Oslo`) and holds each version update
for a three-day `minimumReleaseAge` soak. Digest updates, pin updates, and `@krantho/**` site packages are exempt from
the soak.

Non-major library updates across all five implementations arrive in one grouped pull request
(`non-major dependencies`). GitHub Actions stay in a separate pull request (`GitHub Actions`) pinned by full commit SHA.

Renovate does not bump language floor versions (`java-jdk` is disabled, and `typescript` stays on `<7`). Lockfile
maintenance runs on the first day of each month and merges automatically once all CI checks pass. The soak does not
hold it: the package managers regenerate the lockfiles, so Renovate does not check the release age of each transitive
package they pick (the npm preset turns the soak off for it explicitly).

## Live vendor smoke tests

Live vendor smoke tests call real vendor endpoints with your own credentials. `tck/live_smoke.py` runs them on a
developer machine only and refuses to start when `CI` or `GITHUB_ACTIONS` is set. `just smoke` runs every vendor that
has credentials in all five languages; name vendors and languages to run fewer, and `--dry-run` shows what would run
and the most paid calls it can make, without calling anything.

```sh
just smoke --dry-run
just smoke anthropic --lang rust,ts
just smoke-go anthropic
```

`--models` runs one vendor once per model, each with its own cassettes in `target/live-smoke/<model>/` (a model name
with `/`, as on OpenRouter, makes nested folders), and ends with the list of models that passed; a model that fails does
not stop the next. The five languages send the same requests, so one language is enough to find out how each of a
vendor's models behaves:

```sh
just smoke openai --lang rust --models gpt-6-luna,gpt-5.4-mini
```

A vendor runs when every variable it needs is set, either in the environment or as a file of the same purpose in
`~/.config/llm-client/secrets` (`LLM_CLIENT_SECRETS_DIR` moves it). The file holds the value alone, and the runner
skips a vendor whose file other users can read. A vendor without its credentials is skipped with the names it needs, so
vendors can be added one at a time.

| Target | Required (variable or file) | Optional (variable or file) |
|---|---|---|
| `openai` | `OPENAI_API_KEY` or `openai-api-key` | `SMOKE_OPENAI_MODEL` or `openai-model`, `SMOKE_OPENAI_BASE_URL` or `openai-base-url` |
| `gemini` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) or `gemini-api-key` | `SMOKE_GEMINI_MODEL` or `gemini-model`, `SMOKE_GEMINI_BASE_URL` or `gemini-base-url` |
| `anthropic` | `ANTHROPIC_API_KEY` or `anthropic-api-key` | `SMOKE_ANTHROPIC_MODEL` or `anthropic-model`, `SMOKE_ANTHROPIC_BASE_URL` or `anthropic-base-url` |
| `openrouter` | `OPENROUTER_API_KEY` or `openrouter-api-key` | `SMOKE_OPENROUTER_MODEL` or `openrouter-model`, `SMOKE_OPENROUTER_BASE_URL` or `openrouter-base-url` |
| `azure` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT` (or `azure-openai-api-key`, `azure-openai-endpoint`, `azure-openai-deployment`) | `SMOKE_AZURE_MODEL` or `azure-model`, `SMOKE_AZURE_API_VERSION` or `azure-api-version` |
| `compat` | `SMOKE_COMPAT_BASE_URL` or `compat-base-url`, `SMOKE_COMPAT_MODEL` or `compat-model` | `SMOKE_COMPAT_API_KEY` or `compat-api-key`, `SMOKE_COMPAT_EMBEDDING_MODEL` or `compat-embedding-model`, `SMOKE_COMPAT_TRANSCRIPTION_MODEL` or `compat-transcription-model`, `SMOKE_COMPAT_SPEECH_MODEL` or `compat-speech-model` |

Each configured target runs these checks in order.

1. `unary_text`: unary dispatch verifying non-empty `model_id`, non-empty text, positive token counts, and a normal
   finish reason (`end_turn`, `max_tokens`, or `stop_sequence`).
2. `stream_text`: streaming dispatch fed through `StreamAggregator`, verifying at least one text delta chunk and a
   complete finalized response.
3. `tool_roundtrip`: a `get_weather` tool call on turn 1, asked for in the prompt with tool choice `auto` (Claude Opus
   5.5, Sonnet 5.5 and Fable 5.2 refuse a forced tool choice), followed by a turn 2 `ToolResult` with tool choice set to
   none. A turn 1 that fails with no tool call means the model answered in text instead (a small local model behind
   `compat` can), not that the client is wrong.
4. `structured_output`: JSON Schema response format (`smoke_answer`) verifying valid JSON with `ok: true` and
   `answer: 42`.
5. `prompt_cache`, for `anthropic` (whose wire `prompt_caching` changes), `openai` and `gemini` (which cache a long
   prompt on their own): the same request with a prompt of about 1,800 to 3,400 tokens, depending on the vendor's
   tokenizer, sent twice with `prompt_caching`, verifying that the second reply reports `cached_tokens <= input_tokens`,
   and on `anthropic` that `cached_tokens > 0`. The prompt is above the minimum cacheable length of every current Claude
   and OpenAI model; Gemini's minimum differs per model. OpenAI and Gemini cache as best effort, and some of their
   models read nothing back on a second call made right after the first (or a Gemini prompt is below that model's
   minimum), so on `openai` and `gemini` such a reply is reported as `not_cached` instead of failing.
6. `list_models`: live model listing verifying non-empty ids and, on `anthropic`, `gemini` and `openrouter`, at least
   one published context window.

`compat` then runs a shorter `embeddings`, `transcription`, `speech` and `speech_stream`, each when its model is named:
the vectors of texts that mean the same lie closer, the recording comes back as text, and a sentence comes back as WAV
and as a stream of PCM. A local server may count no tokens, cut a long text and give no word times, so those are not
checked.

`anthropic`, `openai`, `gemini` and `openrouter` then run the edge checks, one for each request feature their adapters
map (`openrouter` has no `prompt_cache`):

| Check | What it verifies |
| --- | --- |
| `unicode` | Several scripts, an emoji, a quote and a backslash go out and come back intact. |
| `reasoning` | Each level from `none` to `high`, one call each; `none` returns no thinking (`gemini` refuses it before the network). |
| `max_tokens` | A reply cut at the smallest `max_tokens` (1, or 16 on `openai` and `openrouter`) finishes as `max_tokens`. |
| `sampling` | `temperature`, `top_p` and `top_k`, one call each; `openai` and `openrouter` refuse `top_k` before the network. |
| `structured_reasoning` | A JSON schema together with reasoning at `low`. |
| `tool_choice_required` | Tool choice `required` returns a tool call. |
| `tool_choice_named` | A named tool is called although the question asks for another one. |
| `parallel_tools` | Two tool calls in one reply, answered in one message with a result and an error result. |
| `stream_tool` | A tool call whose arguments arrive as streamed deltas. |
| `tool_loop` | Streamed rounds over the tools in `tck/smoke-tools.json` until the model answers: schemas with `$ref`, a nullable object, an enum and an array, a hyphenated name, a tool without arguments, a failed result. |
| `media_input` | One message with a PNG and a PDF as data (`tck/smoke-media.json`): the answer names the color of the one and the code word in the other. |
| `tool_media` | A tool gives the PNG and no text: the answer names its color. |
| `web_search` | The provider's web search beside a tool of the caller, streamed: every source has an address and lies inside its text. The answer then goes back whole for a second turn. |
| `web_fetch` | The provider reads `https://example.com` and quotes its heading (`openai` has no such tool). |
| `code_execution` | The provider runs code the model writes and gives the sum it printed, streamed. The answer then goes back whole, in the same container, for a second run (`openrouter` has no such tool here). |
| `computer_use` | The model asks for a screenshot through its provider's own tool, streamed. The call then goes back whole with the PNG as the answer, and the model names its color (`openrouter` has no such tool here). |
| `mcp` | The provider lists the tools of a public MCP server (`https://developers.openai.com/mcp`, no token) and calls them; the answer has a `provider_tool` block and text, and goes back whole for a second turn (`openrouter` has no MCP servers). |
| `tool_search` | Three deferred tools behind the provider's tool search: the model finds and calls the weather tool, and the answer goes back with the result for a second turn (`anthropic` and `openai` only). |
| `thinking_replay` | Streamed reasoning (signed, encrypted on `openai` and `openrouter`, a signed tool call on `gemini`) replayed verbatim with a tool result. |
| `cancel_stream` | Cancelling after the first text delta ends the stream as `cancelled`. |
| `embeddings` | Two texts with the same meaning get vectors that lie closer than a third's, with a token count, and a text that is too long fails as `context_exceeded` (`anthropic` has no embeddings). |
| `transcription` | A short recording (`tck/smoke-media.json`) comes back as text, with word times and a speaker where the provider has them (not `openai`; `anthropic` has no speech to text). |
| `image` | A text gives a JPEG image, and that image sent back with another text gives a changed one (`anthropic` makes no images). |
| `speech` | A sentence (`tck/smoke-media.json`) comes back as WAV audio (`openai` and `anthropic` have no text to speech). |
| `speech_stream` | The same sentence streams as PCM: audio chunks, then one end chunk (where `speech` runs). |
| `error_unknown_model`, `error_bad_key` | The vendor's refusals surface as `status` `404` (`400` on `openrouter`) and `401` (`400` for a key on `gemini`). |

A model may refuse a request feature with a `400` (Opus 5.5 and Fable 5.2 refuse `reasoning: none`; those two and Sonnet
5.5 refuse a forced tool choice; current Claude models refuse the sampling parameters; OpenAI's reasoning models refuse
the sampling parameters and some reasoning levels, and its models without reasoning refuse every level and
`structured_reasoning`; Gemini's pro models refuse `reasoning: minimal`), and OpenRouter answers `404` for an image when
the model takes none. The check then reports `refused_by_model`, or names the refused value in the `reasoning` and
`sampling` lines, instead of failing: the client sent what the spec says, and the vendor decided. An OpenAI model also
decides for itself whether to reason: a `thinking_replay` turn 1 that comes back without reasoning is reported as
`not_reasoned` and replayed without it, as a reply that reads nothing from the cache is reported as `not_cached` and a
`web_search` answer without a source as `not_cited`. The summary lists the refused checks and values and what a model
left out.

Each target makes at most five paid calls per language (46 for `gemini`, 45 for `openai`, 42 for `anthropic`, 40 for
`openrouter`). Refusals and the error checks are not billed, and the vendors bill searches on top of tokens. A target
stops at its first failed check. A target that fails in one language is skipped in the languages after it, so a wrong
key or a retired model costs one call (`--keep-going` runs it
in every language). The run ends with a summary of each language and target, the tokens they used, and whether the
cassettes agree.

Every target calls with [`ResilientRetry`](../guide/retries-and-timeouts.md), as a caller that wants to ride out a
busy vendor would, and an observer that prints one line per HTTP attempt and one per call:

```text
[smoke] attempt target=gemini attempt=1 status=503 duration_ms=812 delay_ms=415 source=backoff
[smoke] call target=gemini operation=dispatch outcome=ok attempts=2 duration_ms=4120
```

An attempt's `status` is `none` when no response head arrived; `delay_ms` and `source` appear only on an attempt the
policy retried. The summary gives each target's median and slowest call, the statuses of its attempts, and how often
it was retried and for how long it waited. A call that ends at the `unary_deadline` (600 s) shows up as a slowest call
of about 600 s and an attempt with status `none`.

Every passing target leaves a cassette of its unary replies in `target/live-smoke/<language>-<target>.json`, recorded
by wrapping the provider in a `RecordingProvider`, so it costs no extra call. A cassette holds request digests and
`LlmResponse` values only: no headers, credentials or hosts. The runner compares the digests of the requests built from
fixed inputs (every entry but tool turn 2, which carries the vendor's call id) across languages, so every language
must turn the same smoke request into the same canonical request.

The default models, used when no model is given, are the same in every language: `gpt-6-luna` (`openai`),
`gemini-3.5-flash-lite` (`gemini`), `claude-haiku-5-5` (`anthropic`), `openai/gpt-6-luna` (`openrouter`), the
deployment name (`azure`), and API version `2025-04-01-preview` (`azure`).

## Live load probe

The smoke tests make one call at a time. `tck/live_load.py` (`just load`) measures what a vendor does when many
callers share one provider: each round starts a pool of callers that each make a few small calls at once, first
without and then with an `AimdLimiter`, all with `ResilientRetry`. It runs in Rust only (`rust/tests/live_load.rs`),
because it measures the vendor and the limiter, not a language, and it checks no contract. Like the smoke tests it
runs only on a developer machine and reads the key the same way.

```sh
just load gemini --model gemini-3.5-flash-lite --callers 10,20,50 --calls 3
just load gemini --model gemini-3.7-flash --callers 20,50 --repeats 3
just load anthropic --callers 10 --limiter aimd --stream
```

A vendor's capacity changes from minute to minute, so one round without and one with the limiter can differ for
reasons of their own. `--repeats` runs each pool size several times; the two limiter settings alternate and swap which
goes first on every repeat, so both see the vendor in the same state. `--stream` streams each call: a stream is bounded
by `stream_idle` between bytes, not by the `unary_deadline`, and its round also reports the time to the first output
chunk, which shows how long the vendor held the request.

Each round prints one line, with its mode (`unary` or `stream`) and repeat: the calls that ended out of the calls it
started (fewer means a caller stopped early), the calls that succeeded, the errors by kind (with the timeout phase),
the statuses of the attempts, the retries and their waits, the 50th and 90th percentile and the slowest of the call
times, attempt times and limiter queue times, and the limit the limiter ended on. Before it starts, the probe prints
how many calls it makes and how many HTTP attempts they can take with retries.

## Documentation site

`.github/workflows/pages.yml` runs on pushes and pull requests to `main` touching `docs/**`, `site/**`, or
`.github/workflows/pages.yml`. It installs `site/` with `pnpm` on Node 26 using full git history and builds the static
output for `https://llmc.descoped.io`. The job then runs `pnpm run check-links` so any broken link fails the run.

On non-pull-request runs on `main`, the `deploy` job publishes `site/out` to GitHub Pages when the repository variable
`PAGES_PUBLISH` is `true`. Locally, run `just site-dev` for a development server or `just site-build` to build and check
links.

## Releases and packaging

Public releases are triggered manually by the owner from `main` using the release workflows described in
[`RELEASING.md`](../../RELEASING.md). Every release shares one `v<version>` tag across the five client packages
(supporting six languages) and the five OpenTelemetry packages in `otel/`, and bumps all ten to that version, but
publishes only the packages it changes: the `Published:` line of the
version's `CHANGELOG.md` section names them, and each release workflow refuses any other
(`.github/scripts/check-release.sh`, `just release-check <version>`). A package that is not published skips that
version on its registry. Every release workflow accepts `dry_run=true` to verify packaging, signing, and metadata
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
| Java OpenTelemetry | `io.descoped.llm:llm-client-otel` | `.github/workflows/release.yml` | Maven Central, a bundle of its own |
| Go OpenTelemetry | `github.com/descoped/llm-client/otel/go` | `.github/workflows/publish-otel-go.yml` | Go module proxy via tag `otel/go/v<version>` (environment `go`) |

`release.yml` builds `java/` and `otel/java/` on Temurin JDK 25 with the `central` and `sign` profiles, one bundle
each, checks each signed bundle against `.github/scripts/check-central-bundle.sh` and `keys.openpgp.org`, uploads each
via the Central Portal publisher API (`step=central`), and creates the GitHub release from `CHANGELOG.md` once
`repo1.maven.org` serves the POMs (`step=github-release`). `publish-rust.yml` and `publish-ts.yml` and their
OpenTelemetry counterparts build and pack in a job without their registry
environment or `id-token`, and publish from a second job that compiles nothing and runs no dependency code
(`cargo publish --no-verify` of the verified commit, `npm publish` of the packed tarball), as `publish-python.yml`
uploads the wheel and sdist built in its own `build` job. See [Getting started](../guide/getting-started.md) for
install commands for every language.
