set shell := ["sh", "-eu", "-c"]

# Run all conformance, TCK server, and implemented language checks.
check: tck-validate tck-server-fmt tck-server-clippy tck-server-test tck-rust tck-go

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

# Format-check, vet, race-test, and run 100% TCK conformance on the Go module.
tck-go:
    test -z "$(gofmt -l go)"
    go -C go vet ./...
    go -C go test -race -count=1 ./...
    python3 tck/verify_parity.py --manifest tck/manifest.json --repo-root . --reports tck-report-go.json
