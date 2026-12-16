---
title: Changing behaviour
description: >-
  The strict order for any behaviour change across the specification, conformance suite and all five implementations.
order: 5
---

# Changing behaviour

Every change to public behaviour, validation rules, or wire translation follows one fixed sequence across the
repository. All five implementations stay aligned because the contract and conformance fixtures change before any
implementation code.

```mermaid
flowchart LR
    spec["spec/v0.1.md & spec/schemas/"] --> tck["tck/ & tck/manifest.json"]
    tck --> rust["rust/ (North Star)"]
    rust --> langs["ts/, python/, java/, go/"]
    langs --> check["just check"]
    check --> docs["docs/ & CHANGELOG.md"]
```

## The mandatory change order

1. Update [`spec/v0.1.md`](../../spec/v0.1.md) and any affected schema under `spec/schemas/`. See
   [Specification](specification.md) for the contract structure and schema layout.
2. Add or update fixtures under `tck/vectors/` or `tck/wire/` and register new cases in `tck/manifest.json`. See
   [TCK](tck.md) for pure vectors, loopback scenarios, and parity reports.
3. Implement the change in `rust/` first until `just tck-rust` passes at full manifest parity.
4. Port the change to `ts/`, `python/`, `java/`, and `go/` until every language passes its TCK target. See
   [Wire adapters](wire-adapters.md) when modifying vendor request or response mappings.
5. Run `just check` from the repository root to verify schemas, `tck/server`, and all five implementations together.
6. Update `docs/`, affected READMEs, and [`CHANGELOG.md`](../../CHANGELOG.md) before opening a pull request.

## Why Rust is the North Star

The Rust crate (`rust/`) serves as the [North Star](../glossary.md#north-star) implementation. Implementing each
change in Rust first settles exact enum variants, error mappings, and ownership boundaries before porting to four other
languages. Rust enforces exhaustive `match` checks and explicit secret zeroing at compile time, which catches missing
branches early.

Conformance fixtures are never weakened or skipped to make one language pass. When an implementation disagrees with a
vector or wire scenario, fix the implementation. A fixture changes only after the specification changes first, and all
five implementations move to the new rule in the same pull request.

## Verification gate before opening a pull request

Run `just check` before opening any pull request that changes the specification, TCK, or an implementation. It
validates schemas, pure vectors, wire scenarios, and `tck/server`. It then runs every language suite and checks all
five parity reports against `tck/manifest.json`.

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

### Compile-checked README quickstart tests

Every language includes a test file that verifies its `README.md` snippets against the public API. Each test runs
inside `just check` and the language's `just tck-*` target, so README examples stay synchronized with the code.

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

## Updating docs, names, changelog and READMEs

Every behaviour or topology change updates its documentation in the same pull request.

- Add an entry under `Unreleased` in [`CHANGELOG.md`](../../CHANGELOG.md) stating what changed and how the TCK pins it.
- Update the single topic page in `docs/`, and update [Names across languages](../guide/names.md) when any public type,
  factory, method, option, or error name changes.
- Update the root [`README.md`](../../README.md) and each language README together with its quickstart test whenever
  public usage or repository topology changes.
