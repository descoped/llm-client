set shell := ["sh", "-eu", "-c"]

# Run all M0 conformance & TCK server checks.
check: tck-validate tck-server-fmt tck-server-clippy tck-server-test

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
    cargo test --manifest-path tck/server/Cargo.toml

# Build the release binary of the shared loopback TCK mock vendor server.
tck-server-build:
    cargo build --release --manifest-path tck/server/Cargo.toml

# Run the shared TCK mock vendor server on an ephemeral loopback port.
tck-server-run port="0":
    cargo run --manifest-path tck/server/Cargo.toml -- --wire-dir tck/wire --port {{port}}
