---
title: Changing behaviour
description: >-
  Mandatory spec-first change order and verification gates across the specification, TCK, and all implementations.
order: 5
---

# Changing behaviour

Every change to public behaviour, validation rules, or wire translation follows one fixed sequence across the
repository. The specification and conformance fixtures change before implementation code, which keeps all five languages
aligned.

```mermaid
flowchart LR
    spec["spec/v0.3.md & spec/schemas/"] --> tck["tck/ & tck/manifest.json"]
    tck --> rust["rust/ (North Star)"]
    rust --> langs["ts/, python/, java/, go/"]
    langs --> check["just check"]
    check --> docs["docs/ & CHANGELOG.md"]
```

## Mandatory change order

1. Update [`spec/v0.3.md`](../../spec/v0.3.md) and any affected schema under `spec/schemas/`. See
   [Specification](specification.md) for the contract structure and schema layout.
2. Add or update fixtures under `tck/vectors/` or `tck/wire/`, register new cases in `tck/manifest.json`, and reference
   them under their rule in `tck/rules.json`. See [TCK](tck.md) for pure vectors, loopback scenarios, and parity
   reports.
3. Implement the change in `rust/` first. `just tck-rust` must pass at full manifest parity.
4. Port the change to `ts/`, `python/`, `java/`, and `go/`. Every language must pass its TCK target. See
   [Wire adapters](wire-adapters.md) when modifying vendor request or response mappings.
5. Run `just check` from the repository root to verify schemas, `tck/server`, and every implementation together.
6. Update `docs/`, affected READMEs, and [`CHANGELOG.md`](../../CHANGELOG.md) before opening a pull request.

## Rust as North Star

The Rust crate (`rust/`) is the [North Star](../glossary.md#north-star) implementation. Implementing each change in
Rust first settles the exact enum variants, error mappings, and ownership boundaries before the change is ported to the
other languages. The Rust compiler rejects a non-exhaustive `match`, so a new variant exposes every missing branch.

Conformance fixtures are never weakened or skipped to make one language pass. When an implementation disagrees with a
vector or wire scenario, fix the implementation. A fixture changes only after the specification changes first, and every
implementation adopts the new rule in the same pull request.

## Pre-PR verification gate

Run `just check` before opening any pull request that modifies the specification, TCK, or an implementation. It
validates schemas, pure vectors, wire scenarios, and `tck/server`, then runs every language suite and verifies every
language's parity report against `tck/manifest.json`.

| Target | Checks run |
| --- | --- |
| `just tck-validate` | Manifest, pure vectors, wire scenarios, and Draft 2020-12 schemas when `jsonschema` is installed |
| `just tck-server-{fmt,clippy,test}` | `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test --locked` |
| `just tck-rust` | `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test --locked`, parity gate |
| `just tck-ts` | `pnpm install --frozen-lockfile`, `typecheck`, `build`, Vitest, parity gate |
| `just tck-python` | `uv sync --frozen`, `ruff check`, `ruff format --check`, `ty check`, `pytest`, parity gate |
| `just tck-java` | `./java/mvnw test javadoc:javadoc`, `-Psafe-buffers` test pass, parity gate |
| `just tck-go` | `gofmt -l`, `go vet ./...`, `go test -race -count=1 ./...`, parity gate |

See [CI and releases](ci-and-releases.md) for the pull-request matrix, `--require-jsonschema` enforcement, and release
gates.

### README quickstart verification

Every language has a test file that verifies its `README.md` snippets against the public API. Each test runs inside
`just check` and the language's `just tck-*` target so README examples stay synchronized with the code.

| Language | Quickstart test file | What it verifies |
| --- | --- | --- |
| Rust | `rust/tests/readme_quickstart.rs` | Compiles snippets under `cargo test` and `cargo clippy`, and checks the loopback factory |
| TypeScript | `ts/tests/readme-quickstart.test.ts` | Runs snippets against loopback and typechecks every verbatim `ts` block in `ts/README.md` |
| Python | `python/tests/test_readme_quickstart.py` | Runs snippets offline and asserts verbatim source matches in `python/README.md` |
| Java | `java/src/test/java/io/descoped/llm/client/ReadmeQuickstartTest.java` | Compile-checks live snippets and runs offline snippets for streaming, tools, JSON, cassettes, and routing |
| Go | `go/readme_quickstart_test.go` | Compile-checks all snippets and runs structured output, list-models, cassette, and routing snippets |

### Documentation and site checks

When a change touches `docs/` or `site/`, run `just site-build`. That target builds the static site into `site/out/`
and runs `pnpm --dir site check-links` to verify every page link, heading anchor, and repository file link.
`just site-build` is separate from `just check`.

## Documentation and changelog updates

Every behaviour or topology change updates its documentation in the same pull request.

- Add an entry under `Unreleased` in [`CHANGELOG.md`](../../CHANGELOG.md) that states what changed and which TCK cases
  cover it.
- Update the single topic page in `docs/`, and update [Names across languages](../guide/names.md) when any public type,
  factory, method, option, or error name changes.
- Update the root [`README.md`](../../README.md) and each language README together with its quickstart test whenever
  public usage or repository topology changes.
