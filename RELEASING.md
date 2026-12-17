# Releasing

Releases are made **only by the owner, or on his explicit word**. Every package is published from `main` only (a tag
`v<version>` in `main`'s history).

Java SNAPSHOTs go only to Descoped's AWS CodeArtifact repository, read publicly at `https://maven.descoped.io/`, for
development across repositories. CI's `snapshot` job publishes them after a green build on `main`:

- a push to `main` touching `java/**` (or shared TCK/schema/workflow paths) publishes the current `X.Y.Z-SNAPSHOT`, and
  so does a run by hand on `main` (`gh workflow run ci.yml --ref main`, needed after a release because the release
  commits carry `[skip ci]`);
- another branch, a pull request, or a tag publishes nothing.

`java/pom.xml` has no `<distributionManagement>`, so plain `deploy` without a target fails and a release version can
never go to `maven.descoped.io`. The `snapshot` job names the target on its command line
(`-DaltSnapshotDeploymentRepository`, SNAPSHOTs only) and attaches sources. The publishing endpoint is in no file of
this repository: CI assumes the role from the organization secret `CODEARTIFACT_SNAPSHOTS_ROLE_ARN`, looks up the
endpoint at runtime, and masks both account and endpoint in the log.

All five packages share one version and one release tag `v<version>` (for example `v0.1.1`), but a release publishes
only the packages it changes. A package nothing changed in skips that version on its registry: there is nothing new to
install, and Maven Central counts every file against a monthly budget. Every package still carries the version on the
tag, so the five versions never drift apart. The version's `CHANGELOG.md` section names the packages the release
publishes, on a line of its own under the heading:

```markdown
## 0.1.1 - 2026-12-20

Published: Go
```

The names are `Rust`, `TypeScript`, `Python`, `Java` and `Go`, separated by commas. `.github/scripts/check-release.sh`
(`just release-check <version>`) checks that line and every package's version. Each publish workflow runs it on the tag
before it builds anything, and refuses a package the line does not name. This holds for tags from `v0.1.1` on: the tag
`v0.1.0` predates the script, so its publish workflows cannot be run again.

1. **Maven Central** (`io.descoped.llm:llm-client`), when the release publishes Java: the `Release` workflow
   (`.github/workflows/release.yml`, step `central`) builds `java/` on Temurin JDK 25, signs jar, POM, sources, and
   Javadoc with the release signing subkey, verifies the exact 16-file bundle and a signature against
   `keys.openpgp.org`, uploads it via the Portal publisher API (`publishingType=AUTOMATIC`), and waits for validation.
2. **GitHub Release** (`v<version>`), for every release: a second run of `release.yml` (`step=github-release`)
   publishes the GitHub release using the `## <version>` section of `CHANGELOG.md` as its notes. When the release
   publishes Java, it waits until the POM is live on `repo1.maven.org`.
3. **The four other languages**, each from the same tag `v<version>`, when the release publishes it:
   - **Rust** (`descoped-llm-client` on crates.io): `.github/workflows/publish-rust.yml` (environment `crates-io`)
   - **TypeScript** (`@descoped/llm-client` on npm): `.github/workflows/publish-ts.yml` (environment `npm`)
   - **Python** (`descoped-llm-client` on PyPI): `.github/workflows/publish-python.yml` (environment `pypi`)
   - **Go** (`github.com/descoped/llm-client/go` via tag `go/v<version>`): `.github/workflows/publish-go.yml`
     (environment `go`)

## Before a release

- `main` is green (`gh run list --branch main --limit 10`) and `just check` passes locally across all five languages.
  The release workflows run packaging and verification checks, not the full TCK suite.
- Opt-in live vendor smoke tests (`just smoke`) have passed with real vendor keys where required.
- `CHANGELOG.md` has a section `## <version>` written for users (what the release brings, highlights, upgrade notes,
  and key fixes), with its `Published:` line. This section becomes the GitHub release notes.
- Every package on `main` carries `<version>`, also those the release does not publish: `rust/Cargo.toml` and
  `rust/Cargo.lock`, `ts/package.json`, `python/pyproject.toml` and `python/uv.lock`. Update them in one PR with
  `CHANGELOG.md` before tagging, so the published artifacts match the exact files committed on `v<version>`.
  (`java/pom.xml` stays at `<version>-SNAPSHOT` until `release:prepare`; for a minor or major version, move it from the
  next patch SNAPSHOT that the last release left to `<version>-SNAPSHOT` in this PR.) The same PR moves the install
  lines of the published packages to the new version (the table in `README.md`, `java/README.md`, `go/README.md`).
- `just release-check <version>` passes on `main` and prints the packages the release publishes.
- Organization secrets reach this repository:
  - `GPG_SIGNING_KEY`, `GPG_PASSPHRASE` (signing subkey of primary key `91AC8EF67A3C2615B47B68C7D25CC8C8B6DAF1D4`,
    whose public key with subkey and verified user ID is on `keys.openpgp.org`), `CENTRAL_TOKEN_USER`,
    `CENTRAL_TOKEN_PASSWORD` for `release.yml`.
  - `CRATES_IO_TOKEN` (for initial crate creation) or crates.io trusted publishing OIDC (`publish-rust.yml`,
    environment `crates-io`) for `publish-rust.yml`.
  - `NPM_TOKEN` (for initial package creation) or npm trusted publishing OIDC (`publish-ts.yml`, environment `npm`,
    with `--provenance --access public`) for `publish-ts.yml`.
  - none for `publish-python.yml`: it publishes through PyPI trusted publishing OIDC (`publish-python.yml`,
    environment `pypi`).
- GitHub environments `maven-central`, `crates-io`, `npm`, `pypi`, and `go` exist with deployment branch policies
  restricted to `main` and `v*` tags.
- When the release publishes Java, the Central Portal's Usage Center has room this month: one release of
  `io.descoped.llm:llm-client` costs **1 release and 16 files** (jar, POM, sources, Javadoc, each with `.md5`, `.sha1`,
  and `.asc`).
- Dry-run the workflows of the packages the release publishes on `main` before cutting the tag (none uploads,
  publishes, or pushes a tag; the release check only warns there):

```sh
gh workflow run release.yml --ref main -f version=0.1.0 -f dry_run=true
gh workflow run publish-rust.yml --ref main -f version=0.1.0 -f dry_run=true
gh workflow run publish-ts.yml --ref main -f version=0.1.0 -f dry_run=true
gh workflow run publish-python.yml --ref main -f version=0.1.0 -f dry_run=true
gh workflow run publish-go.yml --ref main -f version=0.1.0 -f dry_run=true
```

## The steps

Set the versions once in your shell; `${var:?}` prevents accidentally passing an empty string:

```sh
version=0.1.0
next=0.1.1-SNAPSHOT
```

### 1. Prepare: version and tag

Run on JDK 25 (the release JDK, matching `maven.compiler.release` and `release.yml`):

```sh
java -version 2>&1 | head -1
./java/mvnw -B -f java/pom.xml release:prepare -DreleaseVersion="${version:?}" -DdevelopmentVersion="${next:?}"
./java/mvnw -B -f java/pom.xml release:clean
```

Every release runs this step, also one that does not publish Java: it makes the tag. Run `just release-check
"${version:?}"` first; it must print the packages the release publishes.

`release:prepare` tests `java/`, sets `java/pom.xml` to `$version`, commits with `[maven-release-plugin] [skip ci]`,
tags `v$version`, bumps `java/pom.xml` to `$next`, and pushes both commits and the tag to `main` (a protected `main`
needs an owner bypass). Because the commits
carry `[skip ci]` and `ci.yml` has no tag trigger, this starts no CI run. `release:clean` removes `release.properties`
and `pom.xml.releaseBackup`.

### 2. Maven Central (Java)

Only when the release publishes Java; otherwise go to step 3. Run for a release that does not publish Java,
`release.yml` stops before it builds anything.

```sh
gh workflow run release.yml --ref main -f version="${version:?}"
gh run watch
```

`release.yml` checks out `v$version`, verifies it is in `main`'s history and has a `## $version` section in
`CHANGELOG.md`, builds `java/` on Temurin JDK 25 with `-P central,sign -DskipTests -DskipUpload=true`, verifies the
16-file bundle with `.github/scripts/check-central-bundle.sh` and `gpg --verify` against `keys.openpgp.org`, uploads
that exact zip via the Central Portal publisher API (`publishingType=AUTOMATIC`), and waits for validation. The Portal
then publishes automatically in 10 to 60 minutes. A version already on `repo1.maven.org` is skipped.

### 3. GitHub Release

When the release publishes Java, once `repo1.maven.org` serves the published POM (otherwise right after step 1, without
the `curl`):

```sh
curl -sfI "https://repo1.maven.org/maven2/io/descoped/llm/llm-client/${version:?}/llm-client-${version:?}.pom"
gh workflow run release.yml --ref main -f version="${version:?}" -f step=github-release
gh run watch
```

When the release publishes Java, this checks `repo1.maven.org` immediately (failing fast if not synced yet). It creates
or updates the GitHub release `v$version` with the `## $version` section of `CHANGELOG.md` as its notes.

### 4. Publish Rust, TypeScript, Python, and Go

Run the workflows of the packages the release publishes, in any order. Each workflow checks out `refs/tags/v$version`,
verifies it is in `main`'s history, refuses a package the release does not publish, confirms its package manifest
already declares `$version` (Rust, TypeScript, and Python fail closed if the tag's manifest does not match), verifies
the built artifact, and publishes:

```sh
gh workflow run publish-rust.yml --ref main -f version="${version:?}"
gh workflow run publish-ts.yml --ref main -f version="${version:?}"
gh workflow run publish-python.yml --ref main -f version="${version:?}"
gh workflow run publish-go.yml --ref main -f version="${version:?}"
```

- **Rust (`publish-rust.yml`):** skips if `descoped-llm-client` `$version` is already on crates.io; packages and builds
  the crate in a job without the `crates-io` environment, then publishes that commit with `cargo publish --no-verify`
  (nothing is compiled where the token exists), using `CRATES_IO_TOKEN` when present (initial creation) or
  `rust-lang/crates-io-auth-action` OIDC trusted publishing.
- **TypeScript (`publish-ts.yml`):** builds and packs `@descoped/llm-client` in a job without the `npm` environment,
  then, in a job that runs no pnpm or build, skips if already on npm and publishes the packed tarball with
  `--provenance --access public` using `NPM_TOKEN` when present or npm OIDC trusted publishing when unset.
- **Python (`publish-python.yml`):** builds wheel and sdist with `uv build`, validates with `twine check --strict`,
  verifies wheel import, and uploads via `pypa/gh-action-pypi-publish` (`skip-existing: true`) through PyPI trusted
  publishing, with PEP 740 attestations.
- **Go (`publish-go.yml`):** verifies `go/go.mod` module path, `gofmt`, `go vet`, and `go build`, creates and pushes
  annotated tag `go/v$version` on the commit of `v$version`, and warms `https://proxy.golang.org`.

After the first release (`0.1.0`), switch crates.io and npm to OIDC trusted publishing so static tokens are no longer
needed on this repository:

- **crates.io:** in crate settings for `descoped-llm-client`, add trusted publisher `descoped/llm-client`, workflow
  `publish-rust.yml`, environment `crates-io`, then remove `llm-client` from `CRATES_IO_TOKEN`.
- **npm:** run in a local terminal:
  ```sh
  npm trust github "@descoped/llm-client" --repo descoped/llm-client --file publish-ts.yml --env npm --allow-publish --yes
  ```
  Then remove `llm-client` from `NPM_TOKEN`.

### 5. Publish the next Java SNAPSHOT

Because `release:prepare`'s commits carry `[skip ci]`, trigger CI once on `main` so `$next` is published to
`maven.descoped.io`:

```sh
gh workflow run ci.yml --ref main
```

## If something goes wrong

- **`release:prepare` fails before pushing:** run `./java/mvnw -B -f java/pom.xml release:rollback`, fix, and retry.
- **Central upload fails or Portal rejects deployment:** do not blindly rerun (each upload counts against the monthly
  file budget). Inspect Deployments in the Central Portal, drop any failed deployment, fix the root cause, then rerun.
  A `401` indicates invalid `CENTRAL_TOKEN_*`; a signature error indicates `keys.openpgp.org` does not serve the
  signing subkey or verified user ID.
- **Bundle check fails:** inspect `.github/scripts/check-central-bundle.sh` output; nothing was uploaded.
- **Version not on `repo1.maven.org` after an hour:** check the Central Portal before rerunning `step=central`. Once
  on `repo1.maven.org`, `step=central` skips uploading automatically.
- **GitHub release fails:** fix and rerun `step=github-release`; it updates an existing release idempotently.
- **Rust, npm, PyPI, or Go publish fails partway:** fix and rerun; each workflow skips versions/files already published
  (and `publish-go.yml` verifies an existing `go/v$version` tag matches the target commit).
