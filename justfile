set shell := ["sh", "-eu", "-c"]

# Run all conformance, TCK server, and implemented language checks.
check: tck-validate tck-names tck-server-fmt tck-server-clippy tck-server-test tck-rust tck-ts tck-python tck-java tck-go otel
    python3 tck/verify_parity.py --manifest tck/manifest.json --repo-root . --reports tck-report-rust.json tck-report-ts.json tck-report-python.json tck-report-java.json tck-report-go.json

# Validate Draft 2020-12 JSON schemas, TCK vectors, wire scenarios, and manifest parity.
tck-validate:
    python3 tck/verify_parity.py --manifest tck/manifest.json --repo-root .

# Compare the public names of the five languages with docs/guide/names.md.
tck-names:
    python3 tck/verify_names.py

# Check formatting of the shared loopback TCK server.
tck-server-fmt:
    cargo fmt --manifest-path tck/server/Cargo.toml --check

# Run clippy with warnings denied on the shared loopback TCK server.
tck-server-clippy:
    cargo clippy --manifest-path tck/server/Cargo.toml --all-targets -- -D warnings

# Build and test the shared loopback TCK mock vendor server.
tck-server-test:
    cargo test --manifest-path tck/server/Cargo.toml --locked

# Build the release binary of the shared loopback TCK mock vendor server.
tck-server-build:
    cargo build --release --manifest-path tck/server/Cargo.toml

# Run the shared TCK mock vendor server on an ephemeral loopback port.
tck-server-run port="0":
    cargo run --manifest-path tck/server/Cargo.toml -- --wire-dir tck/wire --port {{port}}

# Format, lint, and run 100% TCK conformance on the Rust North Star crate.
tck-rust:
    cargo fmt --manifest-path rust/Cargo.toml --check
    cargo clippy --manifest-path rust/Cargo.toml --all-targets -- -D warnings
    cargo test --manifest-path rust/Cargo.toml --locked
    # another crate of a caller's build can turn this feature on
    cargo test --manifest-path rust/Cargo.toml --locked --lib --features serde_json/arbitrary_precision
    cargo clippy --manifest-path rust/Cargo.toml --all-targets --no-default-features -- -D warnings
    cargo test --manifest-path rust/Cargo.toml --locked --lib --no-default-features
    python3 tck/verify_parity.py --manifest tck/manifest.json --repo-root . --reports tck-report-rust.json

# Typecheck, build, and run 100% TCK conformance on the TypeScript package.
tck-ts:
    pnpm --dir ts install --frozen-lockfile
    pnpm --dir ts run typecheck
    pnpm --dir ts run build
    pnpm --dir ts test
    python3 tck/verify_parity.py --manifest tck/manifest.json --repo-root . --reports tck-report-ts.json

# Lint, format-check, typecheck, and run 100% TCK conformance on the Python package.
tck-python:
    uv --directory python sync --frozen
    uv --directory python run ruff check .
    uv --directory python run ruff format --check .
    uv --directory python run ty check
    uv --directory python run pytest
    python3 tck/verify_parity.py --manifest tck/manifest.json --repo-root . --reports tck-report-python.json

# Lint, build, and test every OpenTelemetry package against otel/vectors.json and the client beside it.
otel: otel-rust otel-ts otel-python otel-java otel-go

otel-rust:
    cd otel/rust && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test

otel-ts:
    pnpm --dir ts install --frozen-lockfile
    pnpm --dir ts run build
    pnpm --dir otel/ts install --frozen-lockfile
    pnpm --dir otel/ts run typecheck
    pnpm --dir otel/ts run build
    pnpm --dir otel/ts test

otel-java:
    ./otel/java/build.sh

otel-go:
    test -z "$(gofmt -l otel/go)"
    go -C otel/go vet ./...
    go -C otel/go test -race -count=1 ./...

otel-python:
    uv --directory otel/python sync --frozen
    uv --directory otel/python run ruff check .
    uv --directory otel/python run ruff format --check .
    uv --directory otel/python run ty check
    uv --directory otel/python run pytest

# Build, javadoc-check, and run 100% TCK conformance on the Java 25 JPMS library (default heap + opt-in safe-buffers).
tck-java:
    ./java/mvnw -B -f java/pom.xml test javadoc:javadoc
    ./java/mvnw -B -f java/pom.xml -Psafe-buffers test
    python3 tck/verify_parity.py --manifest tck/manifest.json --repo-root . --reports tck-report-java.json

# Format-check, vet, race-test, and run 100% TCK conformance on the Go module.
tck-go:
    test -z "$(gofmt -l go)"
    go -C go vet ./...
    go -C go test -race -count=1 ./...
    python3 tck/verify_parity.py --manifest tck/manifest.json --repo-root . --reports tck-report-go.json

# Live vendor smoke tests, local only: `just smoke [VENDOR ...] [--lang rust,ts,...] [--keep-going] [--dry-run]`.
smoke *args:
    python3 tck/live_smoke.py {{args}}

# Run the live vendor smoke tests for Rust only.
smoke-rust *args:
    python3 tck/live_smoke.py --lang rust {{args}}

# Run the live vendor smoke tests for TypeScript only.
smoke-ts *args:
    python3 tck/live_smoke.py --lang ts {{args}}

# Run the live vendor smoke tests for Python only.
smoke-python *args:
    python3 tck/live_smoke.py --lang python {{args}}

# Run the live vendor smoke tests for Java only.
smoke-java *args:
    python3 tck/live_smoke.py --lang java {{args}}

# Run the live vendor smoke tests for Go only.
smoke-go *args:
    python3 tck/live_smoke.py --lang go {{args}}

# Live load probe, local only: many callers share one provider (Rust). `just load gemini --model M --callers 10,20,50`.
load *args:
    python3 tck/live_load.py {{args}}

# Load check of the five clients on loopback, for a quality gate: `just gate-load [--lang rust,ts,...] [--no-build]`.
gate-load *args:
    python3 gate/load/run.py {{args}}

# Compare the five clients on generated requests and responses: `just gate-compare [--seed N] [--case case-N] [--no-build]`.
gate-compare *args:
    python3 gate/compare/run.py {{args}}

# Run the documentation site (site/, krantho static, docs/ as pages) on http://localhost:3000.
site-dev:
    pnpm --dir site install --frozen-lockfile
    pnpm --dir site dev

# Build the documentation site as static files in site/out/ and check that every link resolves.
site-build:
    pnpm --dir site install --frozen-lockfile
    pnpm --dir site build
    pnpm --dir site check-links

# Say which packages the next release publishes: what changed in each since the version last published.
release-changes:
    .github/scripts/release-changes.sh

# Check a release before release:prepare: every package at the version, and CHANGELOG.md names what it publishes.
release-check version:
    .github/scripts/check-release.sh {{version}}
