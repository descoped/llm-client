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
that touch `spec/schemas/**`, `tck/**`, `rust/**`, `ts/**`, `python/**`, `java/**`, `go/**`, or
`.github/workflows/ci.yml`, excluding Markdown files (`!**/*.md`) except `ts/README.md` and `python/README.md` (whose
quickstart tests parse those README files directly). Changes limited to other Markdown files, `docs/**`, `site/**`,
`.github/renovate.json`, or `justfile` skip `ci.yml` completely.

The `changes` job inspects the diff and enables only affected targets: a single-language code change (or an edit to
`ts/README.md` or `python/README.md`) runs that language's matrix alone, while changes to `spec/schemas/**`, `tck/**`
(except `*.md`), `.github/workflows/ci.yml`, or manual dispatch enable `tck` and all five implementations. A pull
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

Every language suite includes an always-on loopback smoke self-test that starts `tck/server` with
`tck/smoke-selftest/smoke-scenarios.json`. The self-test runs the same five smoke assertions against all six target
shapes (`smoke/openai`, `smoke/gemini`, `smoke/anthropic`, `smoke/openrouter`, `smoke/azure`, and `smoke/compat`) and
verifies captured wire traffic.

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

Live vendor smoke tests call real vendor endpoints and never run in pull requests or normal CI. Run all five
implementations with `just smoke`, or run a single target with `just smoke-rust`, `just smoke-ts`, `just smoke-python`,
`just smoke-java`, or `just smoke-go`.

Every `just smoke-*` recipe sets `LLM_CLIENT_LIVE_SMOKE=1` and `SMOKE_REQUIRE_ANY=1`. If no vendor environment variables
are configured, the harness prints the expected variable groups and fails instead of passing without a live call.

```sh
just smoke-python
```

```console
Failed: SMOKE_REQUIRE_ANY is set, but no live smoke vendor environment variables are configured.
```

Each configured target runs five checks in order.

1. `unary_text`: unary dispatch verifying non-empty `model_id`, non-empty text, positive token counts, and a normal
   finish reason (`end_turn`, `max_tokens`, or `stop_sequence`).
2. `stream_text`: streaming dispatch fed through `StreamAggregator`, verifying at least one text delta chunk and a
   complete finalized response.
3. `tool_roundtrip`: forced `get_weather` tool call on turn 1 followed by a turn 2 `ToolResult` with tool choice set to
   none.
4. `structured_output`: JSON Schema response format (`smoke_answer`) verifying valid JSON with `ok: true` and
   `answer: 42`.
5. `list_models`: live model listing verifying at least one entry with non-empty `id` and `capabilities`.

Every language reads the same environment variables and default models.

| Target | Required variables | Optional overrides (default) |
|---|---|---|
| `openai` | `OPENAI_API_KEY` | `SMOKE_OPENAI_MODEL` (`gpt-6-luna`), `SMOKE_OPENAI_BASE_URL` |
| `gemini` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `SMOKE_GEMINI_MODEL` (`gemini-3.5-flash-lite`), `SMOKE_GEMINI_BASE_URL` |
| `anthropic` | `ANTHROPIC_API_KEY` | `SMOKE_ANTHROPIC_MODEL` (`claude-sonnet-4-6`), `SMOKE_ANTHROPIC_BASE_URL` |
| `openrouter` | `OPENROUTER_API_KEY` | `SMOKE_OPENROUTER_MODEL` (`openai/gpt-6-luna`), `SMOKE_OPENROUTER_BASE_URL` |
| `azure` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT` | `SMOKE_AZURE_MODEL` (`AZURE_OPENAI_DEPLOYMENT`), `SMOKE_AZURE_API_VERSION` (`2025-04-01-preview`) |
| `compat` | `SMOKE_COMPAT_BASE_URL`, `SMOKE_COMPAT_MODEL` | `SMOKE_COMPAT_API_KEY` |

## Documentation site

`.github/workflows/pages.yml` runs on pushes and pull requests to `main` touching `docs/**`, `site/**`, or
`.github/workflows/pages.yml`. It installs `site/` with `pnpm` on Node 24 using full git history and builds the static
output for `https://llmc.descoped.io`. The job then runs `pnpm run check-links` so any broken link fails the run.

On non-pull-request runs on `main`, the `deploy` job publishes `site/out` to GitHub Pages when the repository variable
`PAGES_PUBLISH` is `true`. Locally, run `just site-dev` for a development server or `just site-build` to build and check
links.

## Releases and packaging

Public releases are triggered manually by the owner from `main` using the release workflows described in
[`RELEASING.md`](../../RELEASING.md). Every release shares one `v<version>` tag across all five packages (supporting six
languages) and bumps all five to that version, but publishes only the packages it changes: the `Published:` line of the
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

`release.yml` builds `java/` on Temurin JDK 25 with the `central` and `sign` profiles, checks the signed bundle against
`.github/scripts/check-central-bundle.sh` and `keys.openpgp.org`, uploads it via the Central Portal publisher API
(`step=central`), and creates the GitHub release from `CHANGELOG.md` once `repo1.maven.org` serves the POM
(`step=github-release`). `publish-rust.yml` and `publish-ts.yml` build and pack in a job without their registry
environment or `id-token`, and publish from a second job that compiles nothing and runs no dependency code
(`cargo publish --no-verify` of the verified commit, `npm publish` of the packed tarball), as `publish-python.yml`
uploads the wheel and sdist built in its own `build` job. See [Getting started](../guide/getting-started.md) for
install commands for every language.
