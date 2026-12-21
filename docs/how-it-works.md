---
title: How it works
description: The parts a call passes through in llm-client, and how the repository keeps the implementations alike.
order: 1
---

# How it works

![How a call travels from your code to the vendor and back](images/topology.svg)

Your code builds an `LlmRequest` and calls `dispatch`, which returns one typed response, or `dispatch_stream`, which
returns typed chunks. These parts handle the call, in this order.

- **Provider.** A direct factory (`openai`, `anthropic`, `gemini`, `openrouter` and the others) or `create_provider`
  builds it from a profile, which holds endpoint settings and no secret, and a credential, which holds the key. The
  provider keeps its own copy of the key and wipes it on close. Before any network call it refuses a request that
  names an unknown parameter, repeats a tool name, or needs a capability the provider does not advertise.
- **Adapter.** One per provider kind. It turns the request into the vendor's own wire format and reads the answer.
  `openai` speaks Responses, `openai_compatible` speaks Chat Completions, and `anthropic`, `gemini` and `openrouter`
  speak their vendor's API.
- **Egress.** It sends the request over HTTP with timeouts, admits each attempt through an optional limiter, retries
  what the retry policy allows (by default a `429` rate limit), never follows a redirect, honours cancellation, and
  parses a stream's server-sent events within a fixed size limit.
- **Typed response.** Text, thinking, tool uses, token usage and the finish reason. A stream's chunks fold into the
  same `LlmResponse` that `dispatch` returns.

[Embeddings](guide/embeddings.md), [transcription](guide/transcription.md), [images](guide/images.md) and
[text to speech](guide/speech.md) take the same way: the provider gives out an `Embedder`, a `Transcriber`, an
`ImageGenerator` and a `SpeechGenerator`, whose calls go through the same adapter and egress and return vectors, text,
images or audio.

Cassettes and the observer sit around the call. `RecordingProvider` wraps any provider to record its exchanges in a
cassette, and `ReplayProvider` replays a cassette offline. An observer you pass in the client options receives an event
for every HTTP attempt and for every finished call.

## How the repository keeps the implementations alike

![One specification, one shared test suite, an implementation per language](images/repository.svg)

[`spec/v0.1.md`](../spec/v0.1.md) defines the behaviour. The shared tests in [`tck/`](../tck/README.md) check it: pure
vectors for rules, wire scenarios that run each implementation against a loopback HTTP server, and a parity gate that
requires every language to pass the whole manifest. A change goes through the same steps in order: the specification,
the shared tests, Rust, then TypeScript, Python, Java and Go.

## Next

- [Getting started](guide/getting-started.md) installs the library and makes a first call.
- [Architecture](developer/architecture.md) goes through the parts of an implementation one by one.
- [Glossary](glossary.md) defines the terms used here.
