# Changelog

All notable changes to `descoped/llm-client` are documented here.

## Unreleased

### Added
- Normative v0.1 specification (`spec/v0.1.md`) covering the standalone config-lib-free library boundary across Rust, TypeScript, Python, Java, and Go, and 5 HTTP/SSE providers (`openai`, `openai_compatible`, `gemini`, `anthropic`, `openrouter`).
- Draft 2020-12 JSON Schemas (`spec/schemas/`).
- Two-layer executable Conformance TCK (`tck/`): 8 Layer 1 pure vector suites, 5 Layer 2 declarative HTTP+SSE wire suites, `tck/manifest.json`, zero-dependency loopback `tck/server`, and `tck/verify_parity.py`.
- CI workflow (`.github/workflows/ci.yml`) and `justfile` targets for TCK verification.
