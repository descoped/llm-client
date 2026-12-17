set shell := ["sh", "-eu", "-c"]

# Run all conformance, TCK server, and implemented language checks.
check: tck-validate tck-server-fmt tck-server-clippy tck-server-test tck-rust tck-ts tck-python tck-java tck-go
    python3 tck/verify_parity.py --manifest tck/manifest.json --repo-root . --reports tck-report-rust.json tck-report-ts.json tck-report-python.json tck-report-java.json tck-report-go.json

# Validate Draft 2020-12 JSON schemas, TCK vectors, wire scenarios, and manifest parity.
tck-validate:
    python3 tck/verify_parity.py --manifest tck/manifest.json --repo-root .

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

# Run opt-in live vendor smoke tests across all 5 languages (only configured env-var vendors run, and at least one must be
# configured: a run with no keys fails instead of passing without a single live call; never used in PR CI).
smoke: smoke-rust smoke-ts smoke-python smoke-java smoke-go

# Run opt-in live vendor smoke tests for Rust.
smoke-rust:
    LLM_CLIENT_LIVE_SMOKE=1 SMOKE_REQUIRE_ANY=1 cargo test --manifest-path rust/Cargo.toml --test live_smoke -- --ignored --nocapture

# Run opt-in live vendor smoke tests for TypeScript.
smoke-ts:
    LLM_CLIENT_LIVE_SMOKE=1 SMOKE_REQUIRE_ANY=1 pnpm --dir ts exec vitest run tests/live-smoke.test.ts -t "live vendor smoke"

# Run opt-in live vendor smoke tests for Python.
smoke-python:
    LLM_CLIENT_LIVE_SMOKE=1 SMOKE_REQUIRE_ANY=1 uv --directory python run pytest -s tests/test_live_smoke.py -k test_live_vendor_smoke

# Run opt-in live vendor smoke tests for Java 25.
smoke-java:
    LLM_CLIENT_LIVE_SMOKE=1 SMOKE_REQUIRE_ANY=1 ./java/mvnw -B -f java/pom.xml -Dtest=LiveSmokeTest#liveVendorSmoke test

# Run opt-in live vendor smoke tests for Go.
smoke-go:
    LLM_CLIENT_LIVE_SMOKE=1 SMOKE_REQUIRE_ANY=1 go -C go test -v -race -count=1 -run TestLiveVendorSmoke ./...

# Run the documentation site (site/, krantho static, docs/ as pages) on http://localhost:3000.
site-dev:
    pnpm --dir site install --frozen-lockfile
    pnpm --dir site dev

# Build the documentation site as static files in site/out/ and check that every link resolves.
site-build:
    pnpm --dir site install --frozen-lockfile
    pnpm --dir site build
    pnpm --dir site check-links

# Check a release before release:prepare: every package at the version, and CHANGELOG.md names what it publishes.
release-check version:
    .github/scripts/check-release.sh {{version}}
