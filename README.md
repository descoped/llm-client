# llm-client

A direct LLM client for six languages: Rust, TypeScript, Python, Java, Kotlin and Go. It validates the request and the
credential, sends the vendor's native wire request, and returns a typed response or a stream of typed chunks.
Anthropic, OpenAI, Gemini, OpenRouter and any OpenAI-compatible endpoint (Azure OpenAI deployments, local servers such
as Ollama) are supported.

llm-client stops at that boundary. It has no chains, prompt templates, memory stores, retrieval pipelines,
configuration-file loaders or proxy servers, and it adds no framework dependency. The implementations in Rust,
TypeScript, Python, Java and Go (Kotlin uses the Java 25 artifact directly with optional JSpecify nullability
annotations) follow one normative specification ([`spec/v0.3.md`](spec/v0.3.md)) and pass one shared executable test
suite ([`tck/`](tck/README.md)), so behaviour is identical in every language.

![How a call travels from your code to the vendor and back](docs/images/topology.svg)

[How it works](docs/how-it-works.md) describes each component and how the repository enforces cross-language parity.

> **Packages:** published on [crates.io](https://crates.io/crates/descoped-llm-client),
> [npm](https://www.npmjs.com/package/@descoped/llm-client), [PyPI](https://pypi.org/project/descoped-llm-client/),
> [Maven Central](https://central.sonatype.com/artifact/io.descoped.llm/llm-client), and the Go module proxy
> ([pkg.go.dev](https://pkg.go.dev/github.com/descoped/llm-client/go), tags `go/v<version>`). They share one version
> number, and a release publishes only the packages it changes, so a package can skip a version; each `CHANGELOG.md`
> section says which packages it published. Java development `SNAPSHOT` builds, of the client and of its OpenTelemetry
> package, are published from `main` to `https://maven.descoped.io/`.

## Capabilities

- **Unified chat and streaming.** `dispatch` returns an `LlmResponse`; `dispatch_stream` emits typed chunks that fold
  into the same `LlmResponse`. Callers explicitly supply `model` and `max_tokens`.
- **Multimodal inputs.** User messages and tool results support images and PDFs as base64 data or URLs.
- **Provider-hosted tools.** Web search, web fetch, sandboxed code execution, file search, remote MCP servers and tool
  search execute server-side and return typed blocks and citations.
- **Computer use.** Exposes the vendors' computer-control tools: the model requests UI actions, and your application
  executes them and returns screenshots.
- **Embeddings.** Vector embeddings without implicit chunking or truncation.
- **Transcription.** Speech-to-text with word timestamps and speaker diarization where supported.
- **Image generation and editing.** Generates and edits images via hosted APIs or local diffusion servers.
- **Text-to-speech.** Unary and streaming speech synthesis as WAV, raw PCM, MP3, Opus, AAC or FLAC.
- **Decisions.** Probabilities for yes/no, choice and score questions about a text or JSON state, and on OpenAI
  about images.
- **Typed responses and verbatim replay.** Structured text, reasoning, tool calls, normalized token usage and finish
  reasons, preserving opaque reasoning signatures and hosted tool state across turns. A conversation can
  [switch models or providers](docs/guide/models-and-routing.md#switch-models-during-a-conversation) between requests.
- **Preflight validation and secret safety.** Unknown fields, incompatible credentials, duplicate tool names,
  unadvertised capabilities and non-loopback `http://` URLs fail closed before any network call. Secrets are redacted
  everywhere, and each provider owns an isolated copy of the secret bytes and wipes it on close.
- **Pluggable egress and observability.** Per-phase timeouts, replaceable retry policies (default `429` rate-limit
  retries honouring vendor delay hints, opt-in `ResilientRetry` with a shared retry budget), optional `AimdLimiter`,
  native cancellation, per-provider trust anchors and mutual TLS (mTLS), W3C trace context propagation, `LlmObserver`,
  and optional OpenTelemetry packages with a Grafana dashboard.
- **Cross-language cassettes.** Record and replay unary exchanges deterministically without network access.

| Provider kind | Vendor API |
|---|---|
| `openai` | OpenAI Responses (`/v1/responses`); `base_url` can point at any Responses-compatible endpoint |
| `openai_compatible` | Chat Completions, Azure OpenAI deployments, local loopback servers |
| `anthropic` | Anthropic Messages |
| `gemini` | Gemini Developer API and Vertex AI |
| `openrouter` | OpenRouter Chat Completions |
| `system_one` | System One decision protocol (TypeSafe and local servers); decisions only |

## Getting started

Add the package for your language. Each language needs its own toolchain (see
[Build and test](#build-and-test)).

| Language | Package | Add it to your project |
|---|---|---|
| Rust | [`descoped-llm-client`](https://crates.io/crates/descoped-llm-client) (crates.io) | `cargo add descoped-llm-client` |
| TypeScript | [`@descoped/llm-client`](https://www.npmjs.com/package/@descoped/llm-client) (npm) | `pnpm add @descoped/llm-client` |
| Python | [`descoped-llm-client`](https://pypi.org/project/descoped-llm-client/) (PyPI) | `uv add descoped-llm-client` (or `pip install descoped-llm-client`) |
| Java / Kotlin | [`io.descoped.llm:llm-client`](https://central.sonatype.com/artifact/io.descoped.llm/llm-client) (Maven Central) | `io.descoped.llm:llm-client:0.5.0` (Java 25+ / Kotlin JVM 25+) |
| Go | [`github.com/descoped/llm-client/go`](https://pkg.go.dev/github.com/descoped/llm-client/go) (pkg.go.dev) | `go get github.com/descoped/llm-client/go` |

A minimal call in Rust; each language README has the equivalent:

```rust
use descoped_llm_client::{CancellationToken, LlmRequest, Message, openai};

async fn first_call() -> Result<(), Box<dyn std::error::Error>> {
    let provider = openai(std::env::var("OPENAI_API_KEY")?)?;
    let chat = provider.chat().ok_or("the provider has no chat")?;
    let request = LlmRequest::new(
        "gpt-6-luna",
        vec![Message::user("Explain RFC 8785 in one sentence.")],
        256,
    );
    let reply = chat.dispatch(request, &CancellationToken::new()).await?;
    println!("{}", reply.text());
    Ok(())
}
```

Quickstart per language: [Rust](rust/README.md), [TypeScript](ts/README.md),
[Python](python/README.md), [Java / Kotlin](java/README.md), [Go](go/README.md).

## Build and test

Each language builds independently. The tests of every language also build `tck/server` with `cargo` and run
`tck/verify_parity.py` with `python3`, so they require a Rust toolchain and Python 3.

| Language | Toolchain |
|---|---|
| Rust | Rust 2024 (pinned in `rust/rust-toolchain.toml`) |
| TypeScript | Node 24 or later, pnpm |
| Python | Python 3.11 or later, [uv](https://docs.astral.sh/uv/) |
| Java | JDK 25 (the `./mvnw` wrapper is included) |
| Go | Go 1.26 |

[`just`](https://just.systems) runs everything:

```sh
just check       # JSON schemas, the test suite's vectors and scenarios, and every implementation at 100% parity
just tck-rust    # fmt, clippy, tests and the parity gate for rust/
just tck-ts      # typecheck, build, tests and the parity gate for ts/
just tck-python  # ruff, ty, tests and the parity gate for python/
just tck-java    # Maven build, javadoc, tests and the parity gate for java/
just tck-go      # gofmt, vet, race tests and the parity gate for go/
just site-build  # build the documentation site and check its links
```

A single test:

```sh
cargo test --manifest-path rust/Cargo.toml -- tck_conformance_100_percent
pnpm --dir ts exec vitest run -t "<name>"
uv --directory python run pytest -k "<name>"
./java/mvnw -B -f java/pom.xml test -Dtest=TckConformanceTest
go -C go test -run TestTCKConformance100Percent ./...
```

Live vendor smoke tests run only on a developer machine, never in CI: `just smoke` runs every vendor whose credentials
are in the environment or in `~/.config/llm-client/secrets`, in every language
([CI, smoke tests and releases](docs/developer/ci-and-releases.md#live-vendor-smoke-tests)).

## Working with llm-client

- A **provider kind** (`ProviderKind`) selects the wire protocol, a **profile** (`ProviderProfile`) holds validated,
  secret-free endpoint configuration, and a **credential** (`ProviderCredential`) holds the secret and is passed to the
  provider's constructor. The direct factories (`openai`, `anthropic`, `gemini`, `gemini_vertex`, `openrouter`,
  `openai_compatible`, `azure_openai`, `system_one`) wrap all three.
- `LlmResponse` projections (`text`, `thinking`, `tool_uses`, `to_assistant_message`, `parse_json`) provide typed
  access to the response; `collect_stream` consumes a stream and returns the aggregated response.
- `list_models()` returns the models available to a credential, and `reconcile_catalog` compares them with your catalog.
- `RecordingProvider` and `ReplayProvider` record and replay unary exchanges.
- `ClientOptions` configures timeouts, the retry policy, the limiter, TLS and the observer.

## Documentation

The technical documentation is in [`docs/`](docs/README.md), one page per topic, for developers and for AI assistants
that write code against the library. The index lists every page.

| Where | What |
|---|---|
| [llmc.descoped.io](https://llmc.descoped.io) | The published documentation site |
| [`docs/README.md`](docs/README.md) | The index of all pages |
| [`docs/how-it-works.md`](docs/how-it-works.md) | The request path through each component, and how the repository is built and tested |
| [`docs/design.md`](docs/design.md) | Design principles and the wire boundary llm-client owns |
| [`docs/guide/`](docs/README.md#using-llm-client) | Using llm-client: providers, credentials, requests, responses, tool use, provider tools, computer use, reasoning, structured output, streaming, models and routing, embeddings, transcription, images, text-to-speech, decisions, errors, retries, limiters, cancellation, secrets, cassettes, observer, cross-language names, and one page per language |
| [`docs/developer/`](docs/README.md#working-on-llm-client) | Working on llm-client: architecture, specification, conformance suite, wire adapters, changing behaviour, CI and releases |
| [`docs/glossary.md`](docs/glossary.md) | Canonical definitions for library terms |
| [`spec/v0.3.md`](spec/v0.3.md) | The normative specification, with JSON schemas in [`spec/schemas/`](spec/schemas) |
| [`tck/README.md`](tck/README.md) | The shared test suite: vectors, wire scenarios and the loopback server |
| Language READMEs | [Rust](rust/README.md), [TypeScript](ts/README.md), [Python](python/README.md), [Java / Kotlin](java/README.md), [Go](go/README.md) |
| [`CHANGELOG.md`](CHANGELOG.md) | What changed in each release, and which packages it published |
| [`RELEASING.md`](RELEASING.md) | How a release is made: one version for all packages, published only where it changed |

## Contributing

A behaviour change follows a fixed order: `spec/v0.3.md`, the conformance suite in `tck/`, the Rust implementation, then
TypeScript, Python, Java and Go. It is complete when `just check` passes with every language at 100% of
`tck/manifest.json`, and `CHANGELOG.md` and the affected READMEs match the code. Changes land through pull
requests.

## License

[Apache License 2.0](LICENSE).
