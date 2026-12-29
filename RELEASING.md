# Releasing

Releases are made **only by the owner, or on his explicit word**. Every package is published from `main` only (a tag
`v<version>` in `main`'s history).

## The release cycle

The ten packages, the five clients and the five OpenTelemetry packages in `otel/`, share one version and one release
tag `v<version>` (for example `v0.1.1`). Two rules hold for every release:

1. **Bump every package.** All ten carry the new version on the tag, also those the release does not publish, so the
   versions never drift apart.
2. **Publish only the packages that changed**, each to its own registry. A package without changes skips the version:
   there is nothing new to install, and Maven Central counts every file against a monthly budget.

So a registry can lack a version, and that is correct. When 0.3.1 changed only Rust, TypeScript and Go, Maven Central
and PyPI stayed at 0.3.0, while `java/` and `python/` moved on with the others. Never publish an unchanged package to
fill such a gap. The package goes out with the next release that changes it, under that release's version.

The cycle, with the details in the sections below:

1. **See what changed:** `just release-changes`. For each package it finds the version last published, which can be
   older than the last release, and lists the files its users get that changed since then. It ends with the
   `Published:` line that follows. Read the listed changes before you use the line: a manifest that changed only in its
   development dependencies is no reason to publish.
2. **Choose the version**, by the rule in [The version number](#the-version-number), and **ask the owner**, naming the
   version, the packages and their registries. Nothing below starts before the answer.
3. **Bump and describe**, in one pull request: every package to the new version, and the `CHANGELOG.md` section with its
   `Published:` line. See [Before a release](#before-a-release).
4. **Check:** `just release-check <version>` on `main`, and a dry run of the workflow of each package the release
   publishes.
5. **Tag, then publish** the packages on the `Published:` line and no other. See [The steps](#the-steps).
6. **Verify:** install each published package from its registry, and check that the others are still at their earlier
   version. npm and `repo1.maven.org` can take some minutes to show a new version.

## The version number

Before 1.0, Cargo and npm (with a caret, its default) update a project to a new patch version without a change to its
manifest, and the OpenTelemetry packages take every client of their minor version. So:

- **Patch** (0.4.1 to 0.4.2): code written for the last version compiles and runs unchanged in all five languages, and
  the OpenTelemetry packages already published for this minor version work with the new clients.
- **Minor** (0.4.2 to 0.5.0): everything else, for example a public name that is renamed or removed, a new field in a
  Rust struct that users build themselves, or a client that a published OpenTelemetry package does not compile with.

The largest change in any of the ten packages decides, because they share one version.

## Java SNAPSHOTs

Java SNAPSHOTs go only to Descoped's AWS CodeArtifact repository, read publicly at `https://maven.descoped.io/`, for
development across repositories. CI's `snapshot` job publishes them after a green build on `main`:

- a push to `main` touching `java/**` or `otel/java/**` (or shared TCK/schema/workflow paths) publishes the current
  `X.Y.Z-SNAPSHOT`, and so does a run by hand on `main` (`gh workflow run ci.yml --ref main`, needed after a release
  because the release commits carry `[skip ci]`);
- another branch, a pull request, or a tag publishes nothing.

`llm-client` and `llm-client-otel` always carry the same version and are published together. The POM of an
`llm-client-otel` SNAPSHOT depends on the `llm-client` SNAPSHOT of the same build, not on the lowest client that a
release takes: the observer can already use what only that client has.

Neither `java/pom.xml` nor `otel/java/pom.xml` has a `<distributionManagement>`, so plain `deploy` without a target
fails and a release version can never go to `maven.descoped.io`. The `snapshot` job names the target on its command line
(`-DaltSnapshotDeploymentRepository`, SNAPSHOTs only) and attaches sources. The publishing endpoint is in no file of
this repository: CI assumes the role from the organization secret `CODEARTIFACT_SNAPSHOTS_ROLE_ARN`, looks up the
endpoint at runtime, and masks both account and endpoint in the log.

## What a release publishes

The version's `CHANGELOG.md` section names the packages the release publishes, on a line of its own under the heading:

```markdown
## 0.1.1 - 2026-12-20

Published: Go, Go OpenTelemetry
```

The names are `Rust`, `TypeScript`, `Python`, `Java` and `Go` for the clients, and the language followed by
`OpenTelemetry` for the package in `otel/`: `Rust OpenTelemetry`, `TypeScript OpenTelemetry`, `Python OpenTelemetry`,
`Java OpenTelemetry` and `Go OpenTelemetry`. They are separated by commas. `.github/scripts/check-release.sh`
(`just release-check <version>`) checks that line, every package's version, and that every OpenTelemetry package takes
the clients of the released minor version only, from the script's `client_floor` on. Each publish workflow
runs it on the tag's code before it builds anything, and refuses a package the line does not name. It reads the line
from `main`, so a package can join a release after its tag, for example when its registry was not set up in time: add it
to the line on `main`, run its workflow for the version, and run the GitHub release step again for the notes. This holds
for tags from `v0.1.1` on: the tag `v0.1.0` predates the script, so its publish workflows cannot be run again.

1. **Maven Central** (`io.descoped.llm:llm-client` for Java, `io.descoped.llm:llm-client-otel` for Java
   OpenTelemetry), when the release publishes either: the `Release` workflow (`.github/workflows/release.yml`, step
   `central`) builds each on Temurin JDK 25 into a bundle of its own, signs jar, POM, sources, and Javadoc with the
   release signing subkey, verifies each exact 16-file bundle and a signature against `keys.openpgp.org`, uploads each
   via the Portal publisher API (`publishingType=AUTOMATIC`), and waits for validation.
2. **GitHub Release** (`v<version>`), for every release: a second run of `release.yml` (`step=github-release`)
   publishes the GitHub release using the `## <version>` section of `CHANGELOG.md` as its notes. When the release
   publishes a Java artifact, it waits until its POM is live on `repo1.maven.org`.
3. **The other packages**, each from the same tag `v<version>`, when the release publishes it:
   - **Rust** (`descoped-llm-client` on crates.io): `.github/workflows/publish-rust.yml` (environment `crates-io`)
   - **TypeScript** (`@descoped/llm-client` on npm): `.github/workflows/publish-ts.yml` (environment `npm`)
   - **Python** (`descoped-llm-client` on PyPI): `.github/workflows/publish-python.yml` (environment `pypi`)
   - **Go** (`github.com/descoped/llm-client/go` via tag `go/v<version>`): `.github/workflows/publish-go.yml`
     (environment `go`)
   - **Rust OpenTelemetry** (`descoped-llm-client-otel` on crates.io): `.github/workflows/publish-otel-rust.yml`
     (environment `crates-io`)
   - **TypeScript OpenTelemetry** (`@descoped/llm-client-otel` on npm): `.github/workflows/publish-otel-ts.yml`
     (environment `npm`)
   - **Python OpenTelemetry** (`descoped-llm-client-otel` on PyPI): `.github/workflows/publish-otel-python.yml`
     (environment `pypi`)
   - **Go OpenTelemetry** (`github.com/descoped/llm-client/otel/go` via tag `otel/go/v<version>`):
     `.github/workflows/publish-otel-go.yml` (environment `go`)

Each OpenTelemetry package takes the clients of its own minor version (from 1.0 on, major version), from the first one
its observer works with: in `otel/rust/Cargo.toml` the version beside the path, in `otel/ts/package.json` the peer
dependency, in `otel/python/pyproject.toml` the dependency, in `otel/java/pom.xml` the property `llm-client.version`,
and in `otel/go/go.mod` the `require` (its `replace` builds against the client beside it, and a module that depends on
it ignores the `replace`). The client contains what an observer throws, so a package beside a client it does not fit
would lose the telemetry without a sign. Maven has no upper limit that holds: a version range replaces the client the
application asked for. The Java observer therefore checks its client when it is made. So a release that is the first of
its minor version to publish a client also publishes the OpenTelemetry package of that language, and the release check
fails without it. Each package is built and tested against the client in this repository. The Rust and Go packages are
verified against the client on its registry, so a release that publishes the Rust or Go client publishes it before the
OpenTelemetry package.

A client that is left out of the first release of a minor version has to join that release before a later patch version
can publish its OpenTelemetry package, which takes the client from `client_floor` on: `check-release.sh` refuses an
OpenTelemetry package whose lowest client was not published. The alternative is to move `client_floor`, and the client
version in the five manifests, to a version that publishes that client, in the same minor version and no later than the
release.

### First release of a new package

crates.io and npm bind a trusted publisher only to a package that exists, and PyPI binds one to a new project through
a pending publisher. So, once per new package, before its first release:

- **READMEs:** remove the note that the package is not on its registry yet, from its own README and from
  `otel/README.md`, before the tag: the registry shows the README of the tagged version.
- **crates.io:** after the release's `publish-otel-rust.yml` dry run passes, publish the first version by hand from a
  checkout of the tag, with a crates.io token of the owner's own (`cargo publish --locked` in the package's folder).
  Then, in the crate's settings on crates.io, add the trusted publisher: repository `descoped/llm-client`, the
  package's workflow (for example `publish-otel-rust.yml`), environment `crates-io`. Revoke the token.
- **npm:** when the release is about to run, create the package, connect the workflow, then run the workflow, all with
  the owner's npm login. The commands below are for `@descoped/llm-client-otel`:

  ```sh
  # In an empty folder with a package.json of the package's name, repository and a version such as 0.0.1-setup.0
  npm stage publish --access public --tag setup   # prints the stage id
  # When npm serves the package, a few minutes later; the next two ask for two-factor authentication
  npm trust github @descoped/llm-client-otel --file publish-otel-ts.yml --repo descoped/llm-client --env npm \
    --allow-publish
  npm stage reject <stage-id>
  ```

  Staging a package that does not exist creates it with the placeholder version `0.0.0-stage`; the setup version itself
  is never public. The placeholder is public, stays in the list of versions, and is `latest` only until the workflow
  publishes the first real version. A new trusted publisher expires unless a publish through it succeeds within 2 days,
  so run the publish workflow the same day; the first successful publish ends that limit. An expired one cannot be
  edited or renewed: delete it and add a new one.
- **PyPI:** before the release, add a pending publisher on pypi.org (Your account, Publishing): the project name (for
  example `descoped-llm-client-otel`), owner `descoped`, repository `llm-client`, the package's workflow (for example
  `publish-otel-python.yml`), environment `pypi`. The workflow's first upload creates the project.
- **Maven Central** and **Go** need nothing: the namespace `io.descoped` is verified, and a Go module is published by
  its tag.

No publish workflow reads a registry token: after the first version, every release publishes through trusted
publishing.

## Before a release

- `main` is green (`gh run list --branch main --limit 10`) and `just check` passes locally across all five languages.
  The release workflows run packaging and verification checks, not the full TCK suite.
- Opt-in live vendor smoke tests (`just smoke`) have passed with real vendor keys where required.
- `CHANGELOG.md` has a section `## <version>` written for users (what the release brings, highlights, upgrade notes,
  and key fixes), with its `Published:` line. This section becomes the GitHub release notes, so an
  entry says what changed in words: no bare section numbers of the spec, which a reader of the notes cannot follow.
- Every package on `main` carries `<version>`, also those the release does not publish: `rust/Cargo.toml` and
  `rust/Cargo.lock`, `ts/package.json`, `python/pyproject.toml` and `python/uv.lock`, and in `otel/`: `rust/Cargo.toml`
  and `rust/Cargo.lock`, `ts/package.json` and the `VERSION` in `ts/src/observer.ts`, `python/pyproject.toml` and
  `python/uv.lock`, `java/pom.xml`, and the `Version` in `go/observer.go`. Update them in one PR with `CHANGELOG.md`
  before tagging, so the published artifacts match the exact files committed on `v<version>`. (`java/pom.xml` and
  `otel/java/pom.xml` stay at `<version>-SNAPSHOT` until the tag; for a minor or major version, move both from the next
  patch SNAPSHOT that the last release left to `<version>-SNAPSHOT` in this PR.) For a minor or major version the same
  PR also moves the client that the five OpenTelemetry packages take to `<version>`: `client_floor` in
  `check-release.sh` and the five manifests, with the upper limit in `otel/python/pyproject.toml`. For a patch version
  they stay, unless an observer needs something the earlier clients of that minor version do not have.
  `just release-check` fails until both hold. The same PR moves the install lines of the published packages to the new
  version (the table in `README.md`, `rust/README.md`, `java/README.md`, `go/README.md`).
- `just release-check <version>` passes on `main` and prints the packages the release publishes.
- Organization secrets reach this repository:
  - `GPG_SIGNING_KEY`, `GPG_PASSPHRASE` (signing subkey of primary key `91AC8EF67A3C2615B47B68C7D25CC8C8B6DAF1D4`,
    whose public key with subkey and verified user ID is on `keys.openpgp.org`), `CENTRAL_TOKEN_USER`,
    `CENTRAL_TOKEN_PASSWORD` for `release.yml`.
- On npmjs.com, the trusted publisher of each npm package the release publishes is not marked `Expired`. npm checks it
  only when a version is uploaded, so no dry run shows it.
- `publish-rust.yml`, `publish-ts.yml`, `publish-python.yml` and their OpenTelemetry counterparts read no registry
  token: they publish through OIDC trusted publishing for crates.io (environment `crates-io`), npm (environment `npm`,
  with `--provenance --access public`) and PyPI (environment `pypi`). A package's first version needs the steps in
  [First release of a new package](#first-release-of-a-new-package).
- GitHub environments `maven-central`, `crates-io`, `npm`, `pypi`, and `go` exist with deployment branch policies
  restricted to `main` and `v*` tags.
- When the release publishes a Java artifact, the Central Portal's Usage Center has room this month. Each artifact is
  a deployment of its own and costs **1 release and 16 files** (jar, POM, sources, Javadoc, each with `.md5`, `.sha1`,
  and `.asc`): Java or Java OpenTelemetry alone costs 1 release and 16 files, both cost **2 releases and 32 files**.
- Dry-run the workflows of the packages the release publishes on `main` before cutting the tag (none uploads,
  publishes, or pushes a tag; the release check only warns there). The OpenTelemetry workflows' dry run checks what it
  can before the client is on its registry: the Rust one builds against the client beside it when crates.io has no
  client it accepts, and the Go one only warns when the client has no tag yet, without asking the proxy, which would
  remember the missing version for up to 30 minutes.

```sh
gh workflow run release.yml --ref main -f version=0.1.0 -f dry_run=true
gh workflow run publish-rust.yml --ref main -f version=0.1.0 -f dry_run=true
gh workflow run publish-ts.yml --ref main -f version=0.1.0 -f dry_run=true
gh workflow run publish-python.yml --ref main -f version=0.1.0 -f dry_run=true
gh workflow run publish-go.yml --ref main -f version=0.1.0 -f dry_run=true
gh workflow run publish-otel-rust.yml --ref main -f version=0.1.0 -f dry_run=true
gh workflow run publish-otel-ts.yml --ref main -f version=0.1.0 -f dry_run=true
gh workflow run publish-otel-python.yml --ref main -f version=0.1.0 -f dry_run=true
gh workflow run publish-otel-go.yml --ref main -f version=0.1.0 -f dry_run=true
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

Every release runs this step, also one that publishes no Java artifact: it makes the tag. Run `just release-check
"${version:?}"` first; it must print the packages the release publishes.

The tagged commit needs `$version` in both `java/pom.xml` and `otel/java/pom.xml`, and the commit after it `$next` in
both. `release:prepare` writes `java/pom.xml` only: it cannot release the two together, because `otel/java/pom.xml`
names the lowest client the package takes and not the version that is released. So when you run it by hand:

- **Before it:** in the pull request of the release, set the `<version>` of `otel/java/pom.xml` to `$version`, and its
  `project.build.outputTimestamp` to the time of the release.
- **After the last step:** set its `<version>` to `$next` in a pull request of its own. The merge publishes the next
  SNAPSHOT of both artifacts and takes the place of [step 5](#5-publish-the-next-java-snapshot).

Between the two, CI publishes no SNAPSHOT.

`release:prepare` tests `java/`, sets `java/pom.xml` to `$version`, commits with `[maven-release-plugin] [skip ci]`,
tags `v$version`, bumps `java/pom.xml` to `$next`, and pushes both commits and the tag to `main` (a protected `main`
needs an owner bypass). Because the commits
carry `[skip ci]` and `ci.yml` has no tag trigger, this starts no CI run. `release:clean` removes `release.properties`
and `pom.xml.releaseBackup`.

### 2. Maven Central (Java and Java OpenTelemetry)

Only when the release publishes Java or Java OpenTelemetry; otherwise go to step 3. Run for a release that publishes
neither, `release.yml` stops before it builds anything.

```sh
gh workflow run release.yml --ref main -f version="${version:?}"
gh run watch
```

`release.yml` checks out `v$version`, verifies it is in `main`'s history and has a `## $version` section in
`CHANGELOG.md`, and takes the Java artifacts its `Published:` line names. On Temurin JDK 25 it builds `java/` with
`-P central,sign -DskipTests -DskipUpload=true` for `llm-client`, and for `llm-client-otel` installs that client in the
runner's local repository and builds `otel/java/` the same way against it, with `-Dllm-client.version=$version` (the
published POM keeps the lowest client the package requires). It verifies each 16-file bundle with
`.github/scripts/check-central-bundle.sh` and `gpg --verify` against `keys.openpgp.org`, uploads each exact zip via the
Central Portal publisher API (`publishingType=AUTOMATIC`) as a deployment of its own, and waits for validation. The
Portal then publishes automatically in 10 to 60 minutes. An artifact already on `repo1.maven.org` at the version is
skipped, so a rerun uploads only what is missing.

### 3. GitHub Release

When the release publishes a Java artifact, once `repo1.maven.org` serves its published POM (otherwise right after
step 1, without the `curl`):

```sh
curl -sfI "https://repo1.maven.org/maven2/io/descoped/llm/llm-client/${version:?}/llm-client-${version:?}.pom"
curl -sfI "https://repo1.maven.org/maven2/io/descoped/llm/llm-client-otel/${version:?}/llm-client-otel-${version:?}.pom"
gh workflow run release.yml --ref main -f version="${version:?}" -f step=github-release
gh run watch
```

When the release publishes a Java artifact, this checks `repo1.maven.org` for each immediately (failing fast if not
synced yet). It creates or updates the GitHub release `v$version` with the `## $version` section of `CHANGELOG.md` as
its notes.

### 4. Publish Rust, TypeScript, Python, and Go, and their OpenTelemetry packages

Run the workflows of the packages the release publishes, the clients first: the Rust and Go OpenTelemetry packages stop
until their registry serves the client they require. Each workflow checks out `refs/tags/v$version`, verifies it is in
`main`'s history, refuses a package the release does not publish, confirms its package manifest already declares
`$version` (Rust, TypeScript, and Python fail closed if the tag's manifest does not match), verifies the built
artifact, and publishes:

```sh
gh workflow run publish-rust.yml --ref main -f version="${version:?}"
gh workflow run publish-ts.yml --ref main -f version="${version:?}"
gh workflow run publish-python.yml --ref main -f version="${version:?}"
gh workflow run publish-go.yml --ref main -f version="${version:?}"
gh workflow run publish-otel-rust.yml --ref main -f version="${version:?}"
gh workflow run publish-otel-ts.yml --ref main -f version="${version:?}"
gh workflow run publish-otel-python.yml --ref main -f version="${version:?}"
gh workflow run publish-otel-go.yml --ref main -f version="${version:?}"
```

- **Rust (`publish-rust.yml`):** skips if `descoped-llm-client` `$version` is already on crates.io; packages and builds
  the crate in a job without the `crates-io` environment, then publishes that commit with `cargo publish --no-verify`
  (nothing is compiled where the token exists), authenticated by `rust-lang/crates-io-auth-action` OIDC trusted
  publishing.
- **TypeScript (`publish-ts.yml`):** builds and packs `@descoped/llm-client` in a job without the `npm` environment,
  then, in a job that runs no pnpm or build, skips if already on npm and publishes the packed tarball with
  `--provenance --access public` through npm OIDC trusted publishing.
- **Python (`publish-python.yml`):** builds wheel and sdist with `uv build`, validates with `twine check --strict`,
  verifies wheel import, and uploads via `pypa/gh-action-pypi-publish` (`skip-existing: true`) through PyPI trusted
  publishing, with PEP 740 attestations.
- **Go (`publish-go.yml`):** verifies `go/go.mod` module path, `gofmt`, `go vet`, and `go build`, creates and pushes
  annotated tag `go/v$version` on the commit of `v$version`, and warms `https://proxy.golang.org`.
- **The OpenTelemetry packages** (`publish-otel-rust.yml`, `publish-otel-ts.yml`, `publish-otel-python.yml`,
  `publish-otel-go.yml`) do the same for the package in `otel/`, with three differences. The Rust one first resolves
  the client its crate requires on crates.io and stops if it is not there; the crate is packaged against it. The
  Python one installs and imports the wheel beside the client built from the same tag. The Go one verifies the module
  in a job without the `go` environment, stops if `proxy.golang.org` does not serve the client version `otel/go/go.mod`
  requires, then tags `otel/go/v$version` in a job of its own.

### 5. Publish the next Java SNAPSHOT

Because the two commits of the release carry `[skip ci]`, trigger CI once on `main` when both POMs are at `$next`, so
that both artifacts are published to `maven.descoped.io`:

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
  (and `publish-go.yml` and `publish-otel-go.yml` verify an existing `go/v$version` or `otel/go/v$version` tag matches
  the target commit).
- **An OpenTelemetry package stops because its client is not on the registry:** publish the client first
  (`publish-rust.yml`, `publish-go.yml`), then rerun.
- **A publish fails with a trusted-publishing error:** the package has no trusted publisher yet, or on npm one that has
  expired or does not allow `npm publish` (a `404` on the upload, after the provenance is signed); see
  [First release of a new package](#first-release-of-a-new-package).
