# Changelog

All notable changes to `descoped/llm-client` are documented here.

## Unreleased

### Added
- Normative v0.1 specification (`spec/v0.1.md`) covering the standalone config-lib-free library boundary across Rust, TypeScript, Python, Java, and Go, and 5 HTTP/SSE providers (`openai`, `openai_compatible`, `gemini`, `anthropic`, `openrouter`).
- Draft 2020-12 JSON Schemas (`spec/schemas/`).
- Two-layer executable Conformance TCK (`tck/`): 8 Layer 1 pure vector suites, 6 Layer 2 declarative HTTP+SSE wire suites (111 total cases), `tck/manifest.json`, zero-dependency loopback `tck/server`, and `tck/verify_parity.py`.
- Cross-language hardening across all 5 implementations: no-redirect egress policy, printable-ASCII-only credential validation, Azure dot-segment deployment refusal + dot-segment path escaping, strict IPv6 `::1`-only loopback, streaming/unary parity for Gemini prompt-blocks, OpenAI Responses incomplete tool calls & empty-text encrypted thinking `summary: []`, Anthropic mid-stream SSE errors, Chat Completions repeated tool-call names & streaming refusals, per-language quickstart READMEs, and standalone packaging verification.
- Opt-in live vendor smoke test harness (`just smoke` / `just smoke-{rust,ts,python,java,go}`) across all 5 languages covering unary text, streaming + `StreamAggregator`, multi-turn `tool_use` → `tool_result` round-trip with opaque signature preservation, and `ResponseFormat.json_schema` structured output, backed by shared loopback self-test scenarios (`tck/smoke-selftest/`) verified on every `just check` and CI run.

### Changed
- Rust: `ProviderCredential` is now an opaque struct sealing internal `Zeroizing<String>` fields (construct via `api_key`/`oauth_bearer`/`gcp_adc`, inspect via `auth_mode()`/`redacted_string()`/`gcp_project()`/`gcp_location()`).
- Java: encapsulated `HttpEgress` under `io.descoped.llm.client.internal.egress` and changed `module-info.java` to non-transitive `requires java.net.http`.
- Java: made `io.descoped.safe:safe-buffers` an optional Maven dependency (`<optional>true</optional>`, JPMS `requires static io.descoped.safe`) and opt-in feature flag (`SecretStorage.SAFE_BUFFERS` / `-Dio.descoped.llm.client.safeBuffers=true`). Default storage (`SecretStorage.HEAP`) uses private mutable byte buffers wiped on `close()` with zero JVM native-access flags required.
- TypeScript & Python: concrete `LlmProvider` implementations now clone and own their own copy of secret bytes, wipe them on `close()` / `[Symbol.dispose]()` (required on TS `LlmProvider`) and `aclose()` (Python), and fail closed with `configuration` on subsequent operations; closing the caller's `ProviderCredential` right after `create_provider` is safe across all 5 languages.
- Python: separated cooperative `CancellationToken` (`LlmProviderError.cancelled`) from native `asyncio.CancelledError` (re-raised verbatim for `asyncio.timeout`, `asyncio.wait_for`, and `asyncio.TaskGroup`).
- Rust North Star crate (`rust/` → `descoped-llm-client`, lib `descoped_llm_client`): standalone, config-library-free implementation covering all 5 v0.1 HTTP/SSE providers, `zeroize` secret wiping, RFC 8785 JCS cassette recording/replay, and 100% parity against `tck/manifest.json`.
- TypeScript client (`ts/` → `@descoped/llm-client`): strict ESM, zero runtime dependencies, standalone config-library-free implementation covering all 5 v0.1 HTTP/SSE providers, byte-wiped `ProviderCredential`, RFC 8785 JCS cassette recording/replay, and 100% parity against `tck/manifest.json`.
- Python client (`python/` → `descoped-llm-client`, import `descoped_llm_client`): Python ≥3.11, Astral `uv` + `ruff` + `ty`, single runtime dependency (`httpx`), standalone config-library-free implementation covering all 5 v0.1 HTTP/SSE providers, byte-wiped `ProviderCredential`, RFC 8785 JCS cassette recording/replay, and 100% parity against `tck/manifest.json`.
- Java 25 client (`java/` → `io.descoped.llm:llm-client`, JPMS `io.descoped.llm.client`): Java 25, Maven Wrapper, JDK `HttpClient`, off-heap guarded secret memory via `io.descoped.safe:safe-buffers`, encapsulated Jackson 3, standalone config-library-free implementation covering all 5 v0.1 HTTP/SSE providers, RFC 8785 JCS cassette recording/replay, and 100% parity against `tck/manifest.json`.
- Go module (`go/` → `github.com/descoped/llm-client/go`): Go 1.26, stdlib-only (zero external runtime dependencies), standalone config-library-free implementation covering all 5 v0.1 HTTP/SSE providers, byte-wiped `ProviderCredential`, RFC 8785 JCS cassette recording/replay, and 100% parity against `tck/manifest.json`.
- CI workflow (`.github/workflows/ci.yml`) and `justfile` targets verifying all 5 languages at 100% parity against `tck/manifest.json`, plus `snapshot` CI publishing for Java SNAPSHOTs (`io.descoped.llm:llm-client`) to `https://maven.descoped.io/` from `main`.
