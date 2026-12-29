# Changelog

All notable changes to `descoped/llm-client` are documented here.

## Unreleased

### Changed

- **Java OpenTelemetry:** development `SNAPSHOT` builds of `llm-client-otel` are published to
  `https://maven.descoped.io/`, together with those of `llm-client` and at the same version.

## 0.5.0 - 2026-12-28

Published: Rust, TypeScript, Python, Java, Go, Rust OpenTelemetry, TypeScript OpenTelemetry, Python OpenTelemetry, Java OpenTelemetry, Go OpenTelemetry

### Added

- **All languages:** `TokenUsage` has `cache_write_tokens`, the input tokens written to the provider's prompt cache. As
  with `cached_tokens`, `input_tokens` includes them. Anthropic, OpenAI and OpenRouter report the count; Gemini does
  not.
- **All languages:** `LlmResponse` and the `message_delta` chunk have `service_tier`, the service tier that the provider
  reports for the call, in the provider's own word.
- **All languages:** `TokenUsage` has `vendor`, a JSON object with the fields of the provider's usage that no count is
  read from. Examples are Anthropic's region (`inference_geo`), speed and cache writes by lifetime, and Gemini's
  `thoughtsTokenCount`. The end of a stream has the same fields as `dispatch`. The usage in observer events and in
  the outcome a limiter gets has the counts only.
- **OpenTelemetry packages:** the attribute `gen_ai.usage.cache_write.input_tokens` and the counter
  `gen_ai.client.inference.usage.cache_write.input_tokens`, from `cache_write_tokens`. The packages need a client
  that has the field, so their lowest client version moves with this release.
- **Quality gate:** a comparison of the five clients on generated requests and responses, run by hand like the load
  check. It reports every case in which one language sends or returns something else than the others.
- **Tests:** a check that the five languages have the same public names and the same fields in their record types. It
  runs on every pull request that changes a package, the specification, the shared tests or the table of names.
- **Rust:** `MAX_CHOICE_OPTIONS`, `MAX_SCORE_LEVELS`, `MAX_STATE_DEPTH` and `MAX_QUESTION_ID_LEN` are exported from the
  crate root.

### Changed

- **Rust:** `TokenUsage` is `Clone` but no longer `Copy`, because `vendor` holds a JSON object.
- **Rust:** `TokenUsage` has the new public fields `cache_write_tokens` and `vendor`, and `LlmResponse` and
  `StreamingChunk::MessageDelta` have `service_tier`. Code that builds one, or names all its fields in a pattern, names
  these fields too.
- **Python:** a `TokenUsage` cannot be hashed any more, because `vendor` holds a dictionary, and
  `TokenUsage.to_dict()` returns `dict[str, Any]` instead of `dict[str, int]`.
- **Python:** `cache_write_tokens` comes before `web_search_requests` in `TokenUsage`, and `service_tier` before
  `upstream_route` in `LlmResponse`. Pass these arguments by name: a value passed by position now sets the new field,
  without an error.
- **Java:** the constructors of `TokenUsage`, `LlmResponse` and `StreamingChunk.MessageDelta` take the new fields.
- **Go:** the structs `TokenUsage`, `LlmResponse` and `MessageDeltaChunk` have the new fields. A literal without field
  names lists them too. `TokenUsage` can no longer be compared with `==` or be a map key, because `Vendor` is a map.
- **TypeScript, Java:** `MAX_QUESTION_ID_LENGTH` is now `MAX_QUESTION_ID_LEN`, the name the other languages use.

### Fixed

- **OpenAI Responses:** a `thinking` block that is not sent, because another provider created it or it is empty, no
  longer splits the texts around it into two assistant messages. Rust did this for an empty block, the other languages
  for both.

## 0.4.1 - 2026-12-24

Published: Python, Java, Go

This release makes the connect timeout behave the same in all five clients. Rust and TypeScript already did it right and
have no new version. The default stays at 30 seconds, and no code has to change.

### Fixed

- **Python, Java, Go:** `connect_timeout` is one limit for opening the connection: the TCP connect, the tunnel of a
  proxy and the TLS handshake together, as in Rust and TypeScript. Python and Go applied it to the connect and the
  handshake separately, so connecting could take twice as long. Java and Go did not apply it to a proxy that never
  opens the tunnel: the call waited for its deadline, and in Go for at most a minute. In Java, `listModels` through
  such a proxy still waits for its deadline, because the JDK does not report when the tunnel of a `GET` is open.

## 0.4.0 - 2026-12-23

Published: Rust, TypeScript, Python, Java, Go, Rust OpenTelemetry, TypeScript OpenTelemetry, Python OpenTelemetry, Java OpenTelemetry, Go OpenTelemetry

This release makes the five clients behave alike also in the rare cases: spent credit, errors inside an answer,
cancelled streams, many calls at once and output the client does not know. The client reports what the provider said
and leaves out what it did not say. The five clients were compared with each other on generated requests and answers.
The differences that remain are in how a language rounds and reads extreme numbers.

### Highlights

- **System messages where you put them.** A conversation can have several opening `system` messages, and a later one is
  sent in its place where the provider's API has a place for it: see [requests][requests].
- **One set of errors on every provider.** Spent credit is always `rate_limited` with reason `quota`, a refusal by the
  content policy is always `filtered`, and an error inside a `2xx` answer reads like the same error over HTTP: see
  [errors][errors].
- **Nothing is invented and nothing is dropped.** A status or a token count that the provider did not give is absent,
  and output of an unknown type is kept as a `provider_tool` block.
- **Private authorities, client certificates and trace context** for calls through a gateway: see
  [certificates of one provider][certificates].
- **One JSON form in every language** for requests, responses, chunks and models: what one client writes, the others
  read.
- **Text-to-speech as Opus, AAC and FLAC**, where the provider's model makes them: see [speech][speech].

### Upgrading

- Upgrade the OpenTelemetry package together with the client. Version 0.4 of the package takes only clients of 0.4, and
  version 0.3 can lose telemetry with them.
- Expect an absent token count and an absent status of an error, where there was a `0`, `400` or `500` before. In Go the
  counts are pointers, and in Java nullable `Long`s.
- Handle `rate_limited` with reason `quota` where you handled a `402`, and add the finish reason `malformed_output`. A
  `match` or `switch` over all finish reasons needs it.
- Read a speech chunk by its `kind`. It was `type`.
- If you set `chat_capabilities_override`, add `multiple_opening_system_messages` and `later_system_message` when you
  send such messages.

### What changed

- **Spent credit is `rate_limited` with reason `quota` on every provider.** A `402` was `configuration` on OpenRouter
  and `status` elsewhere. It is now `quota` in every operation, also when the error comes after a `2xx` head, and so are
  Anthropic's `billing_error` in a stream and OpenAI's quota codes on any error status. It is never retried. An
  OpenRouter `402` for a full in-flight budget stays `rate`.
- **`rate_limited` carries the provider's error text.** The new optional field `message` has it for `rate` and `quota`,
  in the form of the `message` of `status` and with every credential redacted. The printed error shows it. It is absent
  for `limiter` and when the provider sent no text, and the observer does not receive it. In Java it is
  `providerMessage`. A pattern in Rust or Java that lists the fields of `RateLimited` has this one more.
- **Chat Completions reads and sends `content` as a list of parts.** An answer whose `content` was a list, as Mistral
  sends for reasoning and citations, came back empty. On `openai_compatible` and `openrouter`, in `dispatch` and on a
  stream, a `text` part is now text, a `thinking` part is a `thinking` block with its `signature`, and any other part is
  a `provider_tool` block. A message with signed thinking or a `provider_tool` block of that kind goes back as a list of
  parts.
- **`reasoning_field` can be `content`.** Mistral asks for the whole assistant message back, its thinking included, and
  sends that thinking without a signature. With `reasoning_field` set to `content` on an `openai_compatible` profile, the
  thinking of an answer goes back as a `thinking` part of the message's `content`. Without it, no such thinking is sent,
  as before.
- **A prompt refused by the content policy is `filtered` in every operation.** The codes `moderation_blocked`,
  `content_policy_violation` and `contentFilter` gave `filtered` only for images. They do so now in chat, embeddings,
  transcription, speech and decisions too, together with Azure's `content_filter` and OpenAI's
  `image_content_policy_violation`, which a failed response can carry.
- **`408` is `transient` on every provider.** Only OpenRouter's was. `ResilientRetry` therefore retries it everywhere.
- **An error after a `2xx` head gives the same error as over HTTP.** An `error` object in a `2xx` body, a page of
  `list_models` or a stream event is classified like an HTTP error with that body, on every provider and in every
  operation. A `code` from `400` to `599` is read as the status on OpenAI's Responses API too. An `error` object was
  `parse` in `decide` and `list_models`, and one without a known code was `transient` `500` on Gemini; it is now
  `status`. A text that is too long for an embedding model is `context_exceeded` there as well.
- **An error has a status only when the provider gives one.** The `status` of a `status` or `transient` error is
  optional. An HTTP error always has it. An error after a `2xx` head has it when its object states a `code` from `400`
  to `599`, or a `code` or `type` whose status the provider documents. The client put `400`, `500` or `529` there for
  every other one, such as `server_error` on OpenAI and a failed response without an `error`. Those errors keep their
  kind and print no number: `upstream error: <message>` and `transient upstream error: <detail>`. In Go the absent
  status is `0`.
- **More documented errors after a `2xx` head are recognised.** OpenAI's `slow_down` and `flex_unavailable` are
  `rate_limited`, as they are on an HTTP `429`; they were `status`. Anthropic's `authentication_error`,
  `permission_error`, `not_found_error`, `conflict_error` and `request_too_large` have the status that Anthropic
  documents for them. Its `timeout_error` is `transient` without a status, because Anthropic sends it with several.
- **A token count that the provider did not report is absent.** The counts of `TokenUsage` were `0` then. Each one is
  now optional, and so is the `usage` of a response and of the event of a call: it is absent when the provider reported
  no count at all, in `dispatch` and on a stream alike. A reported `0` stays `0`, and a cassette with a `0` still loads
  with it. A cassette with a `usage` that has no count is refused. In Go the counts and `Usage` are pointers, and in
  Java the counts are nullable `Long`s and `TokenUsage.ZERO` is gone.
- **Upgrade the OpenTelemetry package together with the client.** Version 0.3.0 and earlier read the old counts. With
  this client, the one of Java loses the span and the call metrics of every call that has token counts, the one of
  Python those of every call without a cached count, and the one of Go does not compile. The calls themselves work.
- **An OpenTelemetry package takes only the clients it works with.** Those are the clients of its own minor version, as
  it already was in Rust. The packages of TypeScript and Python say so to the installer. The one of Java throws an
  `IllegalStateException` that names both versions when the observer is made, and no longer loses the telemetry
  without a sign.
- **OpenTelemetry: a reported 0 is on the span.** `gen_ai.usage.input_tokens` and `gen_ai.usage.output_tokens` are set
  when the event has the count, also when it is 0. The cache count and the counters still take only a count above 0, as
  the conventions ask.
- **Chat Completions drops nothing without a sign.** A `content` that is a number, a boolean or an object, a tool call
  that is not a function call, and a unary answer with empty `choices` or without a `message` are `parse`. They gave an
  answer with the content missing.
- **A text without a string is `parse`.** An Anthropic `text` block and an OpenAI `output_text` part whose `text` is no
  string were left out of the answer of `dispatch`. Chat Completions already refused such a part.
- **`dispatch` keeps the text of a cut-off Anthropic answer.** At the token limit the last block is left out when it is
  a call. The client took a text or thinking block with an extra `input` for one, and Python, Java and Go threw or
  panicked when such a block was empty.
- **TypeScript: a stalled proxy no longer holds a call.** When a proxy did not open the tunnel, or its far end stayed
  silent, neither the signal nor a timeout ended the call, and it kept its limiter permit. Now each of them does, and
  `connectTimeoutMs` includes the tunnel and its TLS handshake. A server that answers `101 Switching Protocols` fails
  the call with `http` at once.
- **TypeScript: the digest of a request with signed text or thinking.** `requestToJson` left out the `signature` of a
  text and the `provider` of a thinking block. A cassette recorded in another language did not match such a request.
- **Python and TypeScript: `decide` asks the limiter first.** It wrote the body of its request before the limiter
  admitted the attempt, unlike every other operation.
- **Python: the cost of an OpenRouter answer is not rounded** when the application lowers the precision of its `decimal`
  context.
- **Go: a cassette keeps its own copy of a text's signature.** A caller who changed it in a response changed it in the
  cassette too.
- **Rust: the tests in the published crate compile.** Some of them read files that the crate does not hold.
- **A conversation the provider cannot take is `configuration`.** Empty `messages` and a block in a message of the wrong
  role are refused on every provider before any call. An unknown `tool_use_id` on Gemini and an Anthropic conversation
  that ends on the wrong turn were `internal`.
- **A `system` message stays where the caller put it.** `openai`, `gemini` and `anthropic` took the one `system` message
  from anywhere in `messages` and sent it as the instructions for the whole conversation, so "from now on" became "from
  the start". Now only an opening message, one before the first `user` or `assistant` message, goes there. A later one is
  sent in its place on `openai` and `anthropic`, and there can be several. Anthropic takes it only on newer models and
  after a `user` turn or a paused answer; its `400` comes back as `status`. `openai_compatible` and `openrouter` already
  sent each in its place. The new chat capability `later_system_message` says whether the provider's API has a place for
  one. Every chat advertises it but Gemini's, which has no role for it. Without it a later message is
  `capability_unsupported` before any call, and `chat_capabilities_override` can take it away for a local server whose
  chat template takes only an opening message.
- **Several opening `system` messages on every provider.** `openai`, `gemini` and `anthropic` refused a second one,
  although their APIs take it. Each is now sent on its own, in their order: Anthropic gets one text block of `system` for
  each, Gemini one part of `systemInstruction`, and OpenAI the first as `instructions` and the others as `system`
  messages at the start of `input`. A request with one opening message is unchanged. The new chat capability
  `multiple_opening_system_messages` is advertised by every chat. An application that sets `chat_capabilities_override`
  adds it when it sends several, and leaves it out for a model whose chat template takes only one: a second one is then
  `capability_unsupported` before any call.
- **Gemini on Vertex AI no longer advertises `mcp`.** It has no MCP servers there, so a request with them is
  `capability_unsupported` instead of `configuration`.
- **Gemini images take `count: 1`.** Gemini makes one image a call; a higher `count` is still refused.
- **Thinking that comes as `reasoning_text` on the `openai` provider.** A `reasoning` item of the Responses API has a
  `summary` and a `content`. The client read only the `summary`, so thinking that a server sends in `content` was
  missing, in `dispatch` and on a stream. It is now the text of the `thinking` block.
- **Output of a type the client does not know is no longer dropped.** An Anthropic content block, an output item of
  OpenAI's Responses API or a Gemini part of an unknown type was missing from the answer without a sign. It is now a
  `provider_tool` block with the whole object as `data`, in its place, and goes back to the provider unchanged. This
  also covers types the vendors document today, such as Anthropic's `container_upload` and `compaction` and OpenAI's
  `image_generation_call` and `compaction`. When a block cannot be kept whole, the call fails as `parse`, and the error
  names the type: a stream brings a delta the client cannot put into the block, or an OpenAI message has a part of an
  unknown type. An entry that is no JSON object, or has no `type` where the API gives it one, is `parse` too.
- **A finish reason for malformed output.** `malformed_output` says that the output broke the schema of the request or
  the form of a tool call. Anthropic's `schema_enforcement_failed` and Gemini's `MALFORMED_FUNCTION_CALL`,
  `UNEXPECTED_TOOL_CALL` and `MALFORMED_RESPONSE` give it. They were `filtered` before, which reads as a content filter.
  Discard such an answer and run none of its tool calls. `parse_json` refuses it as `parse`, and
  `extract_coerced_response` with the new `CoercionError` `malformed_output`. A transcript, an image or speech that
  Gemini ends this way is `parse`. The safety category `malformed_tool_call` is removed.
- **Private authorities and client certificates.** `trust_anchors_pem` gives a provider the authorities it trusts, in
  place of the default roots. `client_identity` gives it a certificate chain and a private key for a server that asks
  its callers for a certificate. Both are PEM text, both are checked before any call, and the server's certificate and
  host name are always verified.
- **Trace context.** `trace_context` is a callback that gives each HTTP attempt its W3C `traceparent` and `tracestate`,
  so a gateway or the Claude API can join the caller's trace.
- **Text-to-speech as Opus, AAC and FLAC.** `SpeechFormat` has `opus`, `aac` and `flac` next to `wav`, `pcm` and `mp3`.
  No speech model of Gemini makes them, so a request for one is refused there before the call.
- **A call that a `Limiter` or an observer makes is its own.** When `acquire` or an observer's callback called another
  provider that has no observer, that call was reported as an attempt of the call it ran in, with its usage. In Go,
  `Acquire` therefore gets the context of the caller.
- **Java: a JVM property no longer turns off the check of the host name.** The JDK property
  `jdk.internal.httpclient.disableHostnameVerification` has no effect on a provider. In TypeScript the same holds for
  `rejectUnauthorized: false` on Node's global agent.
- **Rust: a local server needs no certificates.** On a machine without root certificates, such as a minimal container,
  a provider on `http://127.0.0.1` could not be built. It reads no certificates now. For an `https://` provider on such
  a machine, the error says that none were found.
- **Rust: `preserve_order` is a feature of the crate.** The crate turned on `preserve_order` of `serde_json`, which
  Cargo then turns on for every crate of the build. It is now a feature that is on by default. With
  `default-features = false`, `serde_json` keeps the setting of the caller's build, and without it a schema goes out
  with its keys sorted.
- **The token counts of a call that failed or was closed early are reported.** A provider can bill an answer that then
  fails. `usage` of the call event (`on_call_end`) and of `AttemptOutcome` has the latest counts the provider stated in
  the `2xx` answer, for every outcome; it was absent on `error` and `abandoned`. This holds for a stream that fails, is
  cancelled or is closed early, and for a `2xx` body with usage that ends the call with an error, in every operation.
  The counts of a stream that did not end can be lower than those billed, because a provider may state the output tokens
  only at the end. Nothing is estimated, and the errors are unchanged. The OpenTelemetry packages count these tokens
  too.
- **TypeScript and Python: a cancelled stream ends as `cancelled`.** When the caller cancelled between two reads and the
  answer's error or end had already arrived, the stream gave that error or ended normally.
- **Go and Python: a redirect with an address that cannot be read is `status`.** It was `http`, which `ResilientRetry`
  sends again. In Python an address without a host, such as `mailto:`, did the same.
- **JSON nested too deeply to encode is `configuration`.** In Python, TypeScript and Java a schema, an argument or
  `provider_options` like that raised `RecursionError`, `RangeError`, `StackOverflowError` or an exception of Jackson.
  In Rust it ended the process, and now more than 500 levels are refused. In Go it was `internal`. In an answer it is
  `parse`. A cassette of Python copies an answer of any depth.
- **Python: reading a stream while another task closes it is `cancelled`** and no longer an error of `httpx`.
- **Rust and Go: `on_call_end` comes after the stream is torn down.** For a stream dropped early in Rust, and one that
  failed or was cancelled in Go, it came before the connection was closed.
- **A stream that is garbage-collected closes its connection.** A caller that dropped a stream without closing it left
  the connection open in TypeScript, Python, Java and Go. In Java and Go its place at the limiter was lost too.
- **Java: a stream cancelled while a read waits gives back its place at the limiter at once,** and wipes its copy of the
  key. Both waited until the caller closed the stream.
- **Go: a `POST` that an HTTP/2 server refuses is sent once per attempt.** `net/http` sent it again by itself, up to
  thousands of times, past `NoRetry`, the limiter and the observer. It is `http` now, and the retry policy decides.
- **Java: more than about 100 calls run at once on one provider.** The JDK opens one HTTP/2 connection to a server, and
  every call past the number of streams the server allows on it failed with `http`. The client speaks HTTP/1.1 now, as
  in Rust, TypeScript and Python, and opens a connection for each call that runs.
- **TypeScript: a stream reports its call once.** A second iteration of a stream that had ended reported it again.
- **TypeScript: `transcribe` with a `prompt` of `null`** sent the text "null".
- **Rust: a stream whose runtime has shut down fails with `http`.** It ended as if the answer were complete.
- **Go: a cancellation wins over a timeout** also while the body of a refused speech stream is read, and the error about
  the arguments of a tool call no longer quotes a number in them.
- **`null` counts as absent in every request.** Some optional fields of the image, speech, transcription and embedding
  requests refused it when a request was read from JSON. In Rust a list is refused where a request takes an object.
- **The reason of a `filtered` error is redacted.** It could hold a key that the provider repeated.
- **The five clients read malformed answers alike.** A comparison with generated answers found rare differences:
  - Rust: an `error` object beside vectors that cannot be read gives the provider's error.
  - TypeScript: a call that ends after its response, or a text whose item ends twice, on the `openai` provider.
  - Java: a block with a negative index, and a Gemini part that is no object in a replayed message.
  - Go: an Anthropic event without a `type` in its data takes the name of the event.
- **Go: the `Usage` of a stream's last chunk is a copy.** On the `openai` provider, a caller that changed it also
  changed the counts that the observer and the limiter get.
- **Java: numbers of JSON are equal by their exact value.** Two large numbers with the same nearest `double` were equal.
- **One JSON form in every language.** Every request, response, stream chunk, speech chunk, `ModelSpec` and `ModelInfo`
  is written in one JSON form and read back to an equal value, so that what one language writes the others read. An
  error is written only. TypeScript has a writer and a reader for each type, such as `embeddingResponseToJson` and
  `parseEmbeddingResponse`, Python `to_dict` and `from_dict`, Java `toJson` and `fromJson`. Go wrote `ModelSpec` and
  `ModelInfo` with its own field names, and a list that was `nil` as `null`. Go reads a speech chunk with
  `UnmarshalSpeechChunk`. Readers of responses are as strict as those of requests, and a refusal is `configuration`.
- **Rust: a list is refused wherever the JSON form is an object,** also as the whole value of a request, a response, a
  chunk, a `ModelSpec`, a `ModelInfo` or a cassette. A list of the fields' values in their order was read.
- **Every integer has one range in every language.** `dimensions` of an embedding request and `count`, `width` and
  `height` of an image request go to 2147483647, as `max_tokens` does. The `page`, `start` and `end` of a citation, the
  `seed` of an image request, `context_window` and `max_output`, and the counts of a `usage` go to 2^53 - 1. A value
  outside its range is `configuration` when it is read from JSON, and also before the call when code sets it in a
  request. Each language had its own limits or none: TypeScript sent `dimensions` of `1e30`. Python also refuses a
  count that is a `float` or a `bool`.
- **A speech chunk is tagged by `kind`,** as every other union: `{ kind: "audio" }` and `{ kind: "end" }`. It was `type`
  in TypeScript and in the JSON of the other languages.
- **The parameters of a retry policy, `AimdCore` and `AimdLimiter` can be read back in every language,** the defaults
  included. TypeScript and Python did not have them on the policies, and only Java had them on `AimdLimiter`.
- **Go: a credential says its project, its location and whether it is closed:** `GCPProject`, `GCPLocation` and
  `IsClosed`.
- **`RetrySource` has the same as the other vocabularies:** `ALL_RETRY_SOURCES` in TypeScript and `fromWireValue` in
  Java.
- **Names that only some languages had are gone.** The limits of a response body and the default base URLs are no longer
  public constants, and Python has no `credential_from_dict`: use the credential classes.

[requests]: https://llmc.descoped.io/docs/guide/requests/
[errors]: https://llmc.descoped.io/docs/guide/errors/
[certificates]: https://llmc.descoped.io/docs/guide/providers/#certificates-of-one-provider
[speech]: https://llmc.descoped.io/docs/guide/speech/

## 0.3.2 - 2026-12-23

Published: Rust, TypeScript, Python, Java, Go

This release makes `validate_dialect` a check you can rely on: a schema that passes has only what OpenAI, Anthropic and
Gemini all take. It also stops sending a tool as strict when OpenAI's strict mode refuses its schema. Requests and
responses are otherwise the same as in 0.3.1. The OpenTelemetry packages have no changes and stay at 0.3.0. Python and
Java go from 0.3.0 to 0.3.2, because 0.3.1 had no changes for them.

A schema that passed before can be refused now. Three changes cover most of them:

- List every property in `required`, and write a value that may be missing as `"type": ["string", "null"]`.
- Write an `enum` whose value may be missing as an `anyOf` of the `enum` and `{ "type": "null" }`.
- Remove the keywords that are not in the [list][dialect], such as `allOf`, `not` and `format: "uri"`.

What changed:

- **`validate_dialect` refuses what a vendor refuses.** It passed schemas that OpenAI or Claude answers with an error,
  such as an `enum` beside a list of types, an optional property, an array without `items`, a keyword beside `$ref`, and
  `allOf`, `not` or `format: "uri"`. The check is now a closed list of what OpenAI, Anthropic and Gemini all take, and
  any other keyword is refused. The list is in the [structured output guide][dialect]. It was compared with live answers
  of the three vendors.
- **Tools whose schema OpenAI's strict mode does not take are no longer sent as strict.** `is_strict_conformant` answered
  true for a `pattern` with a word boundary or a backreference, which OpenAI answers with HTTP `500`, and for an `enum`
  or `const` value that is not of the node's type. A lookaround written inside a character class or after a backslash is
  no longer taken for one.
- **Documentation:** the reasoning page says how to get the text of Claude's thinking. The structured output page shows
  how to write a schema with many values that may be missing, and says that Claude does not enforce string lengths.

[dialect]: https://llmc.descoped.io/docs/guide/structured-output/#one-schema-for-several-providers

## 0.3.1 - 2026-12-22

Published: Rust, TypeScript, Go

This release makes the closed vocabularies easy to use from configuration: Rust reads every one from its name, and
TypeScript and Go list the ones they did not list before. Requests and responses are the same as in 0.3.0. Python, Java
and the OpenTelemetry packages have no changes and stay at 0.3.0.

- **Rust:** every closed enum is read from its name with `str::parse`, writes it with `as_str`, and lists its values in
  `ALL`, for example `"high".parse::<ReasoningEffort>()`. An unknown name is a `configuration` error that lists the
  names there are. Before, only some of the enums had `as_str` or `ALL`, and none could be parsed without `serde_json`.
- **TypeScript and Go:** the lists that were missing are there: `ALL_IMAGE_FORMATS`, `ALL_IMAGE_BACKGROUNDS`,
  `ALL_SPEECH_FORMATS` and `ALL_AIMD_KEYS` in TypeScript, `AllImageFormats`, `AllImageBackgrounds` and
  `AllSpeechFormats` in Go.
- **Documentation:** the reasoning page says that reasoning is paid from `max_tokens` and how to see it, the retries
  page has timeouts for interactive use, and the names page shows how each language reads a closed vocabulary by name.

## 0.3.0 - 2026-12-22

Published: Rust, TypeScript, Python, Java, Go, Rust OpenTelemetry, TypeScript OpenTelemetry, Python OpenTelemetry, Java OpenTelemetry, Go OpenTelemetry

This release adds decisions, lets a conversation change provider, and makes a stream and a plain call give the same
response. The specification is at 0.3, and every rule in it is held by a shared case, a unit test in every language or
a stated reason.

### Highlights

- **Decisions.** `decide` asks typed questions about a state and gives the probabilities of each answer. It runs on
  TypeSafe's System One protocol, which local servers such as Ollama speak too, on OpenRouter and on OpenAI, where the
  state can hold images: see [decisions](docs/guide/decisions.md).
- **Change provider in the middle of a conversation**, also after reasoning and tool calls: see
  [continue with another provider](docs/guide/reasoning.md#continue-with-another-provider).
- **The provider is the connection, and chat is one of its calls**, beside embeddings, transcription, images, speech
  and decisions: `provider.chat()`, then `dispatch` or `dispatch_stream`.
- **A stream ends in the same response as `dispatch`**, block by block, for every provider.
- **Closing means the same everywhere:** a closed provider sends nothing new and lets the calls that were sent finish.
- **A key that a server repeats in its error text** is redacted before the error reaches the caller.

### Upgrade notes

By language. The entries below give the details.

- **All five languages:**
  - `LlmProvider` is now `Provider`. A chat call is `provider.chat()` and then `dispatch`.
  - `ProviderCapability` is now `ChatCapability`, without `basic_completion` and `multi_turn_reasoning`, and
    `capabilities_override` is `chat_capabilities_override`. `ProviderProfile` has no `default_model` and
    `default_reasoning`. Remove these names from saved profiles, cassettes and catalogs: they are refused.
  - `context_exceeded` has no `limit_tokens` and `requested_tokens`.
  - Exhaustive matches need branches for the chunks `thinking_stop` and `text_signature`, the provider kind
    `system_one` and the operation `decide`.
  - In a saved conversation, a `thinking` block with a `signature` or an `encrypted` value needs its `provider`.
  - `anthropic` refuses `temperature`, `top_p` and `top_k` before the call: its new API version has none of them.
  - `validate_dialect` no longer runs before a call. Call it yourself for a schema that goes to several providers.
- **Rust:** patterns and literals that list every field of `ContentBlock::Text`, `ContentBlock::Thinking`,
  `StreamingChunk::TextDelta`, `StreamingChunk::ThinkingSignature` and `StreamingChunk::ThinkingEncrypted` need the new
  fields. `serde_json` keeps the insertion order of a map in the whole build.
- **Java:** the records of the same names have more components, and `ContextExceeded` has one. The one-argument
  `dispatch` and `dispatchStream` are on `Chat`.
- **Go:** `ChatOnly` is now `NoCalls`, `CapabilitySet` is `ChatCapabilitySet`, and `NewContextExceededError` takes the
  model only. A request read from JSON holds its schemas as `json.RawMessage`.
- **The OpenTelemetry packages** need client 0.3.0 or later.

### Added

- **Decisions, all five languages:** a sixth provider kind, `system_one`, speaks TypeSafe's System One decision
  protocol, and its provider gives out a `Decider` and no chat
  ([the specification](spec/v0.3.md#76-decider-contract), [Decisions](docs/guide/decisions.md)).
  - `decide` asks typed questions about one state, text or JSON, in one call: `yes_no` (with optional definitions of
    yes and no), `choice` (2 to 255 options, in order) and `score` (2 to 10 levels). Each answer comes back typed, in
    question order, with the probabilities, pick, score and confidence the provider sent, a refusal as its own
    answer, and the fields llm-client has no name for under `vendor`. The usage holds `input_tokens`,
    `output_tokens` and `cached_input_tokens` when the provider reports them, and its other usage fields under
    `vendor`.
  - A request that breaks a rule is refused before any network call; an answer that leaves out a question, answers
    one not asked, has probabilities that do not add up to 1, or is nested more than 64 levels deep is `parse`;
    `truncated` and the over-context errors of TypeSafe, llama.cpp and Ollama are `context_exceeded`.
  - The direct factory (`system_one` in Rust and Python, `systemOne` in TypeScript and Java, `SystemOne` in Go)
    defaults to `https://api.typesafe.ai` and takes an API key; an OAuth bearer token goes through
    `create_provider`. Without either it runs on a loopback address, so a local server that speaks the protocol,
    such as Ollama, works as it is. `list_models` reads TypeSafe's model list.
  - `x-typesafe-request-id` joins the diagnostic headers the observer sees, and the observer has the operation
    `decide`; the OpenTelemetry observers name it `decision`. A cassette does not record decisions.
- **Decisions through OpenRouter:** an `openrouter` provider gives out a `Decider` too, beside its chat
  ([the specification](spec/v0.3.md#76-decider-contract)). `decide` sends the same questions and reads the same
  answers as `system_one`, over `POST {base}/decisions` with the kind's key, attribution headers and provider
  preferences. `DecisionResponse.upstream_route` holds the settled cost and the receipt as chat reads them, while the
  raw `cost` fields stay in the usage's `vendor`. OpenRouter's capability `400` for a model that does not take a kind
  of question is `status` with its message, and nothing is refused before the call for a model's name. A provider's
  over-context error that OpenRouter wraps in its message is `context_exceeded`, and the over-context phrases of the
  decision protocol now also hold DeepInfra's `prompt tokens exceed max_num_batched_tokens`.
- **Decisions through OpenAI:** an `openai` provider gives out a `Decider` too, beside its chat, over OpenAI's
  generally available `POST /v1/decisions` route ([the specification](spec/v0.3.md#76-decider-contract)). The
  questions go as a list named by their ids (`predicate`, `choice` with its choices, `score` with its levels), a
  text state as `input` and a JSON state as one `input_json` part. Its capabilities have every question type, a
  JSON state and a refusal, and no definitions of yes and no, which OpenAI's predicate has no field for: a `yes_no`
  question with `true_means` or `false_means` is refused before the call, and so is a JSON array that holds anything
  but objects. The answers are matched by name, OpenAI's refusal of one question is `refused` beside the others'
  answers, and the usage fields no count names stay in the usage's `vendor`. OpenAI's `400` "Decision input exceeds
  the token limit." is `context_exceeded`, and a model without decisions is its `404`, a `status` error.
- **Images in the state of a decision:** a `DecisionState` can be `parts`, a list of `StatePart`s: `text`, `json` and
  `image` (a `MediaSource`, base64 data or an address), in any order; an image alone is one part
  ([the specification](spec/v0.3.md#76-decider-contract)). An `openai` decider sends them as the parts of one user
  message. The new `DecisionCapabilities.state_parts` says whether a decider takes such a state: it is `true` on
  `openai` and `false` on `system_one` and `openrouter`, which refuse one before the call. Also refused before the
  call are a state without parts, a blank text part, a JSON part that breaks a rule of a JSON state, and base64 data
  whose media type is not an image type. An image OpenAI cannot read or fetch is its `400`, a `status` error with its
  message.
- **Decisions in the live smoke tests, all five languages:** a new check, `decisions`, on `openai` and `openrouter`, and
  a new target, `system_one`, for a decision server of one's own (`SMOKE_SYSTEM_ONE_BASE_URL` and
  `SMOKE_SYSTEM_ONE_MODEL`).
- **All five languages:** `StreamingChunk` has a new variant, `thinking_stop`, which has no fields and closes the open
  reasoning block ([the specification](spec/v0.3.md#41-streamingchunk-17-variants)). A stream has it only when another
  reasoning block follows directly. Code that matches on every variant needs a branch for it.
- **All five languages:** a web search can be limited to a time: `web_search` has a new option, `time_range`, with a
  `start` and an `end` ([the specification](spec/v0.3.md#24-canonical-requests--messages)). Only the Gemini API has a
  field for it, so the other providers and Vertex AI refuse it before the call.
- **All five languages:** a `text` block and a `text_delta` chunk have an optional `phase`, which is what OpenAI says
  the text is: `commentary`, a remark on the way to the answer, or `final_answer`
  ([the specification](spec/v0.3.md#7-normative-wire-adapter-contracts)). It goes back to OpenAI with the message, as
  OpenAI asks. It was dropped, and a model that does not get it back can stop early. A Rust pattern or literal of
  `ContentBlock::Text` and `StreamingChunk::TextDelta` has the new field, and the Java records `ContentBlock.Text` and
  `StreamingChunk.TextDelta` have one more component.
- **All five languages:** the signature Gemini puts on a text is kept and sent back, as Google recommends
  ([the specification](spec/v0.3.md#7-normative-wire-adapter-contracts)). It was dropped. A `text` block has an optional
  `signature`, and `StreamingChunk` has a new variant, `text_signature`, which closes the text block it belongs to. A
  text that Gemini signs in the middle of an answer is therefore a block of its own. Code that matches on every variant
  needs a branch for it.
- **All five languages:** a `thinking` block has a `provider`, which says whose `signature` or `encrypted` value it
  holds, and so have the chunks `thinking_signature` and `thinking_encrypted`
  ([the specification](spec/v0.3.md#24-canonical-requests--messages)). A block with one of the values and no `provider`
  is refused before the call, as `configuration`. In a saved conversation, set it to the kind of the provider that gave
  the answer.
- **Rust, Java and Go:** code that builds or takes apart these types needs the new fields. The records
  `ContentBlock.Text`, `ContentBlock.Thinking`, `StreamingChunk.ThinkingSignature` and
  `StreamingChunk.ThinkingEncrypted` have one more component, `signature` last on a text, `provider` last on a thinking
  block and first on the two chunks. A Rust pattern or literal that lists every field of the same variants, and a Go
  literal without field names, need it too.

### Changed

- **All five languages:** the `anthropic` provider uses Anthropic's API version `2026-10-21`
  ([the specification](spec/v0.3.md#7-normative-wire-adapter-contracts)). That version has no `temperature`, `top_p`
  or `top_k` on any model, so a request to `anthropic` with one of them is refused before the call, as
  `configuration`. A text with citations in a user message goes out without them, because Anthropic refuses them there.
- **All five languages:** no body is decompressed any more. Every request, streamed or not, sends `Accept-Encoding:
  identity`; a `2xx` answer with another `Content-Encoding` is `parse` without its body being read, and an error answer
  with one is classified by its status and headers ([the
  specification](spec/v0.3.md#61-timeouts-options--redirect-policy-clientoptions)). Python and TypeScript asked for
  compressed answers and unpacked them before they counted the bytes, so in Python a small body could fill the memory;
  Rust and Java read a compressed body as if it were text.
- **Breaking, all five languages:** the provider is the connection, and chat is one of the calls it gives out, as
  embeddings, transcription, images and speech already were
  ([the specification](spec/v0.3.md#25-provider-chat-and-chatcapability)).
  - `LlmProvider` is now `Provider`: its name, kind, authentication mode, `list_models`, closing, and the optional
    call interfaces `chat()`, `embedder()`, `transcriber()`, `image_generator()` and `speech_generator()`.
  - `Chat` holds `capabilities()`, `min_output_tokens()`, `dispatch` and `dispatch_stream`. A chat call is
    `provider.chat()` and then `dispatch`; every adapter gives out a chat.
  - `ProviderCapability` is now `ChatCapability`, without `basic_completion`: having a `chat()` is what it said.
    A cassette or a saved `ModelSpec` catalog that lists `"basic_completion"` is refused when it is loaded: remove
    that value from the file. Go's `CapabilitySet` is now `ChatCapabilitySet`.
  - `ClientOptions.capabilities_override` is now `chat_capabilities_override`. An empty set is a chat that advertises
    nothing, not an unset override.
  - The pre-flight check takes the chat, the provider kind and the authentication mode. Its `max_tokens` message no
    longer names the provider.
  - Go's `ChatOnly`, embedded by a provider of your own, is now `NoCalls`, which has none of the call interfaces; the
    provider defines the ones it has. Java's one-argument `dispatch` and `dispatchStream` overloads are on `Chat`.
- **All five languages:** `context_exceeded` has no `limit_tokens` and `requested_tokens` any more: no provider's error
  filled them. In Go, `NewContextExceededError` takes the model only, and in Java `ContextExceeded` has one component.
- **All five languages:** a `base_url` is judged as written, by the same rules everywhere ([the
  specification](spec/v0.3.md#23-providerprofile-and-profileerror)). Port 0, a host that looks like an IPv4 address
  and is none (`1.2.3.999`), an empty label (`gw..example`), a label that starts or ends with `-`, a character no host
  name has, an `xn--` label that is not the Punycode of a name (`xn--a`), and a path with a broken percent escape or a
  character that must be percent-encoded are `invalid_base_url`. Each was accepted in some languages and refused in
  others. A label longer than 63 characters or a name longer than 253 is refused too.
- **All five languages:** the schema of a `json_schema` response format is sent as the caller wrote it
  ([the specification](spec/v0.3.md#52-cross-provider-json-schema-dialect-validate_dialect)). `validate_dialect` no
  longer runs before the call: it refused `minimum`, `maximum` and other keywords that OpenAI and Gemini take, because
  Claude does not. A provider that refuses a schema answers with its own `400`, a `status` error with its message. The
  function stays for a schema that goes to several providers.
- **All five languages:** `ProviderProfile` has no `default_model` and `default_reasoning` any more, and
  `ChatCapability` no `multi_turn_reasoning`. No call read them, so setting them had no effect. A profile, a cassette
  or a `ModelSpec` catalog in JSON that has one of them is refused.
- **TCK:** `tck/rules.json` maps every paragraph, list item, table row and code block of the specification to what
  holds its rules: cases, unit tests in every language, or the reason why neither can. `tck/verify_parity.py` fails on
  text that is new or changed, on a rule that nothing holds and on a case that no rule asks for. The rules that had no
  case have one, or a unit test in every language.
- **The specification is at 0.3:** [`spec/v0.3.md`](spec/v0.3.md) replaces `spec/v0.1.md`, and the `$id`s of the JSON
  schemas and the `spec_version` of the shared cases follow it. It takes up everything in this release, and its rules
  are the ones the shared cases and all five languages are checked against.

### Fixed

- **All five languages:** a conversation can go on with another provider after an answer with reasoning or a tool call
  ([the specification](spec/v0.3.md#7-normative-wire-adapter-contracts)). Checked against the APIs.
  - Reasoning that only the first provider can read is left out. Gemini answered `400` to a signature from Claude, and a
    `thinking` block without a signature was refused before a call to `anthropic`.
  - The first call of an answer that another provider gave goes to Gemini with the `thoughtSignature` Google documents
    for it. Gemini answered `400`.
  - A character that Anthropic does not take in the id of a call, such as a colon, goes to it as `_`, in the call and in
    its result. Anthropic answered `400`.
- **All five languages:** a text that is too long for the model behind OpenRouter is `context_exceeded` in an
  embeddings call also when OpenRouter keeps the provider's text in `error.metadata.raw`. It was `status` with `400`
  ([the specification](spec/v0.3.md#72-embedder-contract)).
- **Go:** `provider_options` that add a key beside a schema, such as `text.verbosity` on OpenAI, leave the schema's
  keys in the caller's order. They were sorted, which changes the order in which the model writes its answer.
- **Go:** the text of a `filtered` error names the reason (`request filtered: recitation`). It said
  `request filtered: {}`.
- **Java:** a cancellation is no longer lost when a wait begins in the same instant: a listener that
  `CancellationToken.onCancel` registers while another thread cancels always runs, and runs once. The call could wait
  for its whole retry delay.
- **Java:** `phase` of `ContentBlock.Text` and `StreamingChunk.TextDelta` is declared `@Nullable`, so Kotlin reads it
  as `String?`.
- **Python:** a duration, a sampling value or a speech speed that no double can hold is refused with `configuration`,
  and a stream whose `usage` is nested too deeply ends with `parse`. They raised `OverflowError` and
  `RecursionError`.
- **Rust:** `parse_decision` no longer panics on a score question without levels.
- **All five languages:** a `429` from OpenAI with the code `billing_not_active` is `rate_limited` with `reason: quota`
  and is not retried ([the specification](spec/v0.3.md#62-retry-policy-and-limiter)). It was retried as a rate limit,
  although the account's owner has to review the billing first.
- **All five languages:** `parse_json` reads the JSON of an answer that comes after other text, as it does when a model
  searches the web first. It joined every text of the response and failed with `parse`. It now leaves out OpenAI's
  commentary and the text before the last call of a provider's tool
  ([the specification](spec/v0.3.md#43-llmresponse-projections-message-tool-helpers-direct-factories--collect_stream)).
- **All five languages:** `validate_dialect` takes what OpenAI, Anthropic and Gemini all take. Checked against
  the three APIs.
  - `type` may be a list, such as `["string", "null"]`, and `minLength`, `maxLength` and a `pattern` without a
    lookaround are allowed. They were refused.
  - The limits of 24 optional properties and 16 `anyOf` branches are gone, with their constants. They hold for some
    models of one vendor, which counts properties with a union and not branches. A vendor that refuses the size of a
    schema answers with its own `400`.
- **All five languages:** `sampling.top_k` is sent to `openrouter` and `openai_compatible`, which have it (vLLM, SGLang,
  llama.cpp and LM Studio among the servers). It was refused before the call; `openai` and `anthropic` have none and
  refuse it.
- **All five languages:** four answers that vendors document are read as the vendor means them.
  - A response with `x-should-retry: false`, which OpenAI and Anthropic send when the same request must not be sent
    again, ends the call. The policies that retry repeated it before.
  - OpenAI's `server_is_overloaded` and `service_unavailable_error` inside a stream or a `2xx` body are `transient` with
    `503`, not `status` with `400`.
  - Anthropic's `timeout_error` inside a stream is `transient` with `504`, not `status` with `400`.
  - OpenRouter's `402` for a full in-flight budget, which passes when running calls end, is `rate_limited` with its
    `Retry-After`, so the default policy waits and an `AimdLimiter` slows down. Any other `402` stays `configuration`.
- **Go:** a stream closed early releases its limiter permit as `cancelled` also when its whole answer, or its error, had
  already arrived. The permit now follows what the reader of the stream saw, as in the other languages; before, a short
  answer closed after its first chunk counted as a success that grew an `AimdLimiter`.
- **All five languages:** a tool whose `strict` is unset is sent to OpenAI with `strict: true` only when OpenAI takes its
  schema. `is_strict_conformant` said yes to an object that may be null and is not closed, an array without `items`, a
  property without a type, a `$ref` with a description beside it, a `$ref` to nothing, an object without `properties`,
  a pattern with a lookaround and objects nested more than 10 levels deep, and OpenAI refused the whole request with
  a `400`. It now also says yes to `minLength` and `maxLength`, and to keywords such as `pattern` on a string that may
  be null.
- **All five languages:** a credential that a server repeats in its error text no longer reaches the error. A gateway
  that wrote the key it was sent into its answer put that key into the message of the `LlmProviderError`, and so into
  the caller's logs. Each occurrence of the provider's key or token, and of an MCP server's token, is now replaced with
  `<redacted:api_key>` or its own kind, for every call and stream, before the limiter and the retry policy see the
  error. The match is exact, so a key of any form is found.
- **TypeScript:** a stream that was closed finds its end when it is read again, as the specification says. It ended as
  `cancelled`.
- **TypeScript and Java:** the error of a text that is not JSON no longer quotes a piece of the text, which could be a
  part of a key. Java gives the line and the column.
- **Rust, TypeScript and Java:** the error about streamed tool arguments that are not a JSON object no longer quotes
  them. It is made outside the call that knows the key, so a key a server put there reached the caller's logs. Nor does
  TypeScript's `responseParseJson` quote the text it could not read, or the error about a decision answer that holds a
  key twice name that key in Rust, TypeScript and Python.
- **Python:** `connect_timeout` bounds opening the connection only, as in the other languages. It also cut off the
  sending of a large request on a slow line.
- **Python:** a `CancellationToken` that calls in several event loops share wakes all of them. Only the loop that waited
  last woke at once.
- **Python:** a provider or a stream used from a second event loop raises `LlmProviderError` of kind `configuration`
  that says so, before anything is sent. It raised asyncio's `RuntimeError`. `aclose()` works from any event loop.
- **Python:** no cookie a server sets is stored or sent back, as in the other languages.
- **Python, TypeScript, Java and Go:** closing a provider means the same in each: it returns at once, sends nothing
  new, and lets a request that was sent finish, its body and stream included ([the
  specification](spec/v0.3.md#17-explicit-budgets-and-native-cancellation)). A call that waits in the limiter, for a
  retry or between two pages of `list_models` ends at once as `configuration`, and so does one that was sent, failed
  and would be retried.
  - **Python and Java** broke the calls that were running: they failed as `http`, a stream lost the rest of its answer,
    and an error body was cut short. The HTTP client now closes when the last call or stream ends.
  - **All four** left a call in the limiter's queue or in a retry's wait there until the wait was over or the deadline
    ended it as `upstream_timeout`. TypeScript asked the limiter once more before it refused.
  - **Go** closes the HTTP/2 connection of a closed provider when its last call ends, and not 90 seconds later.
- **TCK:** scenarios state each moment a close can reach a call, and the error text of a closed provider.
  `client_options.close_times`, `pause_before_first_chunk_ms` and a `wait_ms` on the recording limiter are new, and a
  connection can break after `delay_headers_ms`. In Rust, `close_after_ms` drops the provider, so the scenarios whose
  calls finish run there too.
- **Python, TypeScript, Java and Go:** closing a stream while another task, thread or goroutine waits for its next chunk
  ends that wait as `cancelled`. In Go the stream seemed to have ended, so a cut-off answer looked complete; Python
  raised `RuntimeError` from `aclose()`, TypeScript waited for the next bytes, and Java gave `http`. A Go stream gives
  no chunk any more once it is closed.
- **Python, TypeScript and Java:** a stream that is read while it is being closed is reported to the observer as
  `abandoned`. A read that found the end because of the close reported the call as `ok`.
- **Go:** text that is not well-formed Unicode is refused as `configuration` in a `json.RawMessage` and in
  `OpenRouterProviderPreferences` too. A request read from JSON with the escape of a lone surrogate is refused; it was
  read, and sent, with U+FFFD in its place.
- **All five languages:** the error body of a stream's request is read within what is left of `awaiting_response`. It
  got the whole time again.
- **TypeScript:** a response header sent more than once is read as in the other languages: the first `Retry-After` is
  the delay hint, and an event has all values of a diagnostic header. Node dropped the second `Retry-After`.
- **TypeScript, Python and Go:** a request the provider refuses, such as one with a `temperature` of NaN, fails through
  a `RecordingProvider` with the provider's own error, `configuration`. It was `internal`. A cancelled call through one
  is `cancelled` first, in Rust and Java too.
- **Rust, TypeScript, Java and Go:** the digest of a request that JSON cannot carry is `internal`, as in Python. It was
  the digest of another request, with the text or the number replaced.
- **All five languages:** `openrouter_referer` and `openrouter_title` with a space at either end are refused as
  `configuration` when the provider is built. The space was dropped on the way, and Python failed each call as `http`.
- **Java:** an IPv6 `base_url` whose IPv4 tail has a leading zero, such as `https://[::1.2.3.04]`, is refused, as in the
  other languages.
- **Java:** an image or audio answer of more than about 75 MB is read up to the limit of 256 MiB. It was `parse`.
- **Go:** the getters of `ProviderProfile` give out copies, so a profile cannot be changed through them, and a provider
  keeps its own copy of `OpenRouterReferer` and `OpenRouterTitle`.
- **Rust:** `ToolSearch` is re-exported at the crate root, like every other provider tool's options type.
- **Rust, TypeScript and Java:** a `400` from an OpenAI-compatible server whose body is JSON but not an object, such as
  a bare string, is `status` with its text, as in Python and Go, also when the text names a context length. It was
  `context_exceeded`.
- An empty `finish_reason` from a Chat Completions server counts as absent
  ([the specification](spec/v0.3.md#7-normative-wire-adapter-contracts)). In Rust, TypeScript, Python
  and Java it ended a streamed tool call, so arguments that came in a later chunk were lost and the call had an empty
  input. In all five languages a whole answer with one was `filtered`.
- **Releases:** a release stops when an OpenTelemetry package uses a name that the lowest client it accepts does not
  have, and the Go package is also built against that client from the module proxy before it is tagged.
- **Rust:** a decision's answer with a number in it no longer fails as `parse` when another crate of the build turns on
  `serde_json`'s `arbitrary_precision` feature. The README's install line names the version its examples are written
  for.
- **TypeScript:** a connection refused by every address of a host, such as `localhost`, says so: the `http` error had
  an empty detail. A model list that is not UTF-8 is `parse` on `openai`, `openai_compatible` and `openrouter` too;
  the bad bytes were replaced in the model's id.
- **Java:** `decide` encodes its body once the limiter has admitted the attempt, as every other call does.
- **Go:** a stream whose context is cancelled ends its goroutine and gives its place in the limiter back also when the
  caller does not call `Close` and chunks are still waiting.
- **All five languages:** a non-`2xx` answer keeps its status when its body breaks off or stalls. It was `http` or
  `upstream_timeout`, so a `429` cut short was not retried as a rate limit and the limiter did not see it.
- **All five languages:** a recursive `$ref` that goes through a property named `definitions` or `$defs` is refused
  by `validate_dialect`, as every other cycle is. A cycle is reported at the same definition in every language, whatever
  order the schema's map keeps.
- **Rust, TypeScript, Java and Go:** a request read from JSON whose `schema` or `input_schema` is not a JSON object is
  refused, as Python refuses it.
- **All five languages:** the probabilities of a decision's answer may add up to `1` within `0.02`. The limit was
  `1e-6`, so an answer from a server that rounds each probability, as Ollaya does to four decimals, failed as `parse`:
  three options of a third each add up to 0.9999.
- **All five languages:** a date in `Retry-After` is read alike everywhere, by RFC 9110. The date decides, also when
  the server names the wrong weekday (Rust and Java gave no hint); a day its month does not have is no hint (Java read
  the last day of it); a leap second is read; a two-digit year is the latest one at most 50 years ahead; and Go no
  longer takes names in another case or fractions of a second. The Rust crate no longer depends on `httpdate`.
- **Rust and Go:** the keys of a JSON schema are sent in the order the caller gave them, as the other languages send
  them. They were sorted, so a model asked for `reasoning` and then `answer` wrote the answer first. The Rust client
  turns on `serde_json`'s `preserve_order` for it, with 1.0.129 as the lowest version, so a `serde_json::Map` keeps
  its insertion order in the whole build that uses the client. In Go a `json.RawMessage` or a struct keeps its order;
  a `map` has none and is sent sorted. A request read from JSON holds its schemas as `json.RawMessage`, no longer as a
  `map[string]any`.
- **Python:** a speech answer nested deeper than the interpreter's parser goes is `parse`. It raised `RecursionError`.
- An embedding in base64 with bits left over after its last byte is `parse` in Python, TypeScript and Java too, and an
  event of Gemini's speech stream that is not a JSON object is `parse` in Rust, Python and TypeScript too.
- **All five languages:** the chat adapters read an answer by the same rules
  ([the specification](spec/v0.3.md#7-normative-wire-adapter-contracts)). Before, some of them, or
  `dispatch` and a stream of one adapter, gave different results.
  - `data: [DONE]` at the end of a Responses stream, as OpenRouter sends it, is passed over. It was `parse`.
  - A tool call that comes without an id gets one in `dispatch` too, on Chat Completions and Responses. llama.cpp sends
    such calls, and each had an empty id, so no result could name its call. A computer call without a `call_id` takes
    its item's `id`.
  - A streamed Chat Completions call starts at its name. An id that came in an earlier chunk is kept for it; Go started
    a call without a name there.
  - A `2xx` body or a stream event that is not a JSON object, and a `2xx` body without `choices`, `output`, `content`
    or Gemini's `candidates` and `promptFeedback`, is `parse`. A missing field gave an empty answer.
  - An `error` object in a `2xx` body is that error on `openai`, `gemini` and `anthropic` too, classified as on a
    stream.
  - An error object after a `2xx` head that has no message says `upstream stream error`, and a `transient` error of
    Chat Completions names the vendor's code, or else its type. An integer code outside 400 to 599 is not read as a
    status.
  - A prompt that is too long is `context_exceeded` also in SGLang's words and with the error type older llama.cpp
    sends, and OpenRouter's `context_length_exceeded` is one whatever the code and the message say.
  - A `usage` that is `null` or no object counts as absent. At the end of a Responses stream a list, a string or a
    number there gave a usage of zero, except in Go. An Anthropic `message_delta` without one keeps the counts of
    `message_start`.
  - A Responses stream whose last event has no `status` takes it from the event's name, so an answer with a tool call
    ends as `tool_use`, and the item of a tool that OpenAI runs is passed on also when no event had added it.
  - Gemini gets back an id of the caller's that starts with `gemini:` but does not end in a UUID in its usual text form.
    Some languages took it for a minted one and left it out.
- **All five languages:** a stream gives the same blocks as `dispatch` for the same answer
  ([the specification](spec/v0.3.md#7-normative-wire-adapter-contracts)).
  - Reasoning blocks that follow each other directly stay apart on a stream, with a `thinking_stop` between them. Two
    `reasoning` items of the Responses API became one block when the first had no encrypted value, and the encrypted
    values of two items without a summary were glued into one that OpenAI cannot read.
  - Gemini's `text` parts that follow each other are one text block in `dispatch` too, and so are its `thought` parts
    up to a signature.
  - An Anthropic thinking block with no text and no signature is left out in `dispatch` too.
  - Tool arguments that are neither a string, `null` nor absent are `parse`. They became an empty input, in `dispatch`
    and on a stream.
  - A piece of tool arguments for a call that has ended, or never started, is `parse` on Chat Completions, Responses
    and Anthropic. It was dropped or added to another call. On Anthropic each piece goes to the call its index names,
    also when a server tool's call is open beside it. A Chat Completions call without a name is no longer a call
    with an empty name: it is left out, or `parse` when it has arguments.
  - A Responses stream that brings no delta for a call's arguments, a text, a refusal or a reasoning summary takes them
    from the event that ends them, and an item that no event announced is read there too. The arguments became an empty
    input, and the rest was lost.
  - What an Anthropic stream already has at a block's start, a text, a thinking or a tool's input, is kept. An `input`
    there that is not an object is `parse`.
  - A Chat Completions refusal no longer hides the content and the tool calls that come with it: `dispatch` left them
    out, and a stream joined refusal and content into one text.
  - An Anthropic answer without a `stop_reason`, a Gemini one without a `finishReason`, and a Gemini one with neither a
    candidate nor a `blockReason` is `parse` in `dispatch` too, also when the field is empty. They were `end_turn`: both
    vendors leave the field out only of an answer that is not finished.
  - An Anthropic call that is followed by an empty text or an unknown block in an answer that ends at `max_tokens` is
    kept in `dispatch` too. It was taken for the call that was cut off.
  - The citations of an Anthropic text are kept on a stream when another block starts or ends beside it. They were
    dropped.
  - Gemini's `args` of a call that are not an object are `parse` on a stream too, as in Java. The other languages passed
    them on as the call's arguments.
  - An Anthropic answer with a tool call whose `stop_reason` is `end_turn` ends as `tool_use` in `dispatch` too.
  - A token count that a later `usage` of a Gemini or Chat Completions stream, Gemini's speech stream too, leaves out
    keeps its value. It became zero, or absent on the speech stream.
  - An empty `cost` from OpenRouter counts as absent; it was an empty `settled_cost_usd`, except in Go.
  - A Responses answer whose status is `queued`, `in_progress`, `cancelled` or unknown is `parse`. It was an empty or
    partial answer that ended as `end_turn`, also with `background: true` in the provider options.
- **All five languages:** embeddings, transcription, images and speech of Gemini read an answer as its chat does. An
  `error` object in a `2xx` body is that error, classified, so a `503` there is `transient`; it was `parse`. A
  transcript, an image or speech without a `finishReason` is `parse`, on the speech stream when it ends without one: it
  is not finished, and was given as a whole answer.
- **All five languages:** an event of Gemini's speech stream that fails gives none of its audio; the parts before the
  bad one were given. The audio of earlier events is still given before the error.
- **Python:** a speech answer whose body is not valid JSON, such as one with `NaN`, is no longer read for an `error`
  object.
- **TypeScript, Python, Java and Go:** a vendor's JSON that writes a lone surrogate as an escape (`"\ud800"`) anywhere
  is malformed, as in Rust: an answer or a stream event is `parse`, a tool call's arguments are `invalid_tool_args` or
  `parse`, `parse_json` refuses it, and an error body is taken as text
  ([the specification](spec/v0.3.md#common-response-rules)). Go put U+FFFD in its place without a word, and the others
  handed over a string that no UTF-8 text can hold. The halves of a pair split over two events are no longer joined.
- **TypeScript, Python, Java and Go:** the body of an answer read as JSON must be UTF-8 without a byte order mark, on
  every operation; any other is `parse`, as in Rust. TypeScript and Go replaced the bytes that are not UTF-8, Python and
  Java read UTF-16 and UTF-32 too, and TypeScript, Python and Java skipped a byte order mark.
- **All five languages:** an error body with bytes that are not UTF-8 is read with those bytes replaced. Rust, Python
  and Java did not find `insufficient_quota` or a delay hint in it, and in Go the message kept the raw bytes.
- **All five languages:** `max_tokens`, `top_k`, `max_uses`, `max_content_tokens` and `max_results` have one upper
  bound, 2147483647, and a larger value is `configuration`, read from JSON or set in code. Each language had its own
  bound or none.
- **Go and Java:** bytes in a stream that are not UTF-8 are replaced as the WHATWG decoder replaces them, as in the
  other languages: Go wrote one U+FFFD for a whole run of them, and Java one for an encoded surrogate instead of three.
- **Go:** a request or a cassette whose JSON holds an unknown key or a wrong value is an `LlmProviderError` of kind
  `configuration`, as in TypeScript, Python and Java. It was a plain error. Text that is no JSON is still refused by
  `encoding/json` itself, with its own error.
- The Java tests close every credential and provider they create, also when an assertion fails, so no secret is
  left for the garbage collector to wipe.

## 0.2.0 - 2026-12-21

Published: Rust, TypeScript, Python, Java, Go, Java OpenTelemetry, Go OpenTelemetry

Not yet on their registries: Rust OpenTelemetry, TypeScript OpenTelemetry, Python OpenTelemetry. Each waits for its
registry's publishing setup.

A minor release of the clients, and the first release of their OpenTelemetry packages. The same contract runs in
every language, held to the shared test suite.

### Highlights

- **More than chat.** A provider now gives out an embedder, a transcriber (speech to text), an image generator and a
  speech generator (text to speech, also streamed), each where its vendor offers one: see
  [embeddings](docs/guide/embeddings.md), [transcription](docs/guide/transcription.md),
  [images](docs/guide/images.md) and [speech](docs/guide/speech.md).
- **Tools the provider runs.** `provider_tools` covers the vendor's own web search and web fetch, code execution, file
  search, MCP servers and tool search. Computer use has a request field of its own. A tool can ask for strict arguments,
  and a tool result can hold images and PDFs.
- **Images and PDFs as input** in a user message, and reasoning through OpenRouter and the Chat Completions dialect.
- **Retries and admission you choose.** A pluggable `RetryPolicy`: `RateLimitRetry` (the default), `ResilientRetry`
  and `NoRetry`. An optional `Limiter`: `AimdLimiter` adapts how many attempts run at once. `rate_limited` says whether
  the limit is a rate or a quota.
- **`provider_options`** on every request passes vendor fields the contract does not name, and refuses one that
  collides with a field it does.
- **`list_models`** reports what the provider publishes about each model, and nothing it does not.
- **OpenTelemetry.** An optional package per language reports every call as a span and as metrics, with a Grafana
  dashboard (`otel/`).

### Upgrade notes

Breaking changes, by language. The entries below give the details.

- **All five languages:**
  - `ClientOptions.retry_policy` replaces `max_rate_limit_retries`.
  - `ModelInfo.capabilities` holds what the provider publishes, not the adapter's set.
  - `ReasoningEffort` has two more levels, `xhigh` and `max`, for exhaustive matches.
- **Rust:**
  - `HttpEgress::new` is removed, and the `egress` module is private.
  - `ProviderProfileParams` has the field `reasoning_field`.
- **Java:**
  - `RetryDecision.STOP` is gone; use `RetryDecision.stop()`.
  - `ProviderProfileParams` has `reasoningField`.
  - The canonical constructors of `LlmRequest`, `EmbeddingRequest`, `TranscriptionRequest` and `ImageRequest` take one
    more component, `providerOptions`.
- **Go:** both `LlmObserver` methods take the caller's `context.Context` first.
- **The OpenTelemetry packages** need client 0.2.0 or later.

### Changed

- **Breaking in Java:** the constant `RetryDecision.STOP` is gone; `RetryDecision.stop()` is the one way to stop, as the
  other languages have one. The decision is a record, so any two stops are equal.
- **Breaking, all five languages:** `list_models` tells what the provider publishes about each model. Until now
  `ModelInfo.capabilities` held the adapter's own set for every entry, so a transcription or embedding model was listed
  with the same tools and reasoning as a chat model.
  - `ModelInfo.capabilities` and `capabilities_for(model)` are gone. Use `capabilities()` for what the adapter can send;
    it returns the same set `capabilities_for` did.
  - New optional fields: `input_modalities` and `output_modalities` (`text`, `image`, `audio`, `video`, `document`, the
    names of the OpenTelemetry GenAI conventions, or the provider's own name for anything else), `reasoning_efforts`,
    `tool_use` and `structured_outputs`. Anthropic and OpenRouter publish them, each a different part; Gemini publishes
    limits, and OpenAI only the id.
  - Anthropic's `context_window` and `max_output` and OpenRouter's `max_output` are filled in.
  - An absent field means the provider does not publish it, never that the model lacks it, and no call is refused because
    of a published fact.
  - Java's `ModelInfo` has a new canonical constructor, and `new ModelInfo(id)` for an entry with only an id.
- **All five languages:** one line of a stream may be 32 MiB (`MAX_SSE_LINE_BYTES`) instead of 1 MiB, the same as one
  event. Vendors send a whole event as one line, so a file or an image over about 750 kB from Gemini ended
  `dispatch_stream` with `parse`, while `dispatch` accepted the same answer.
- **Breaking in Go:** both methods of `LlmObserver` take the caller's `context.Context` as their first argument, so an
  observer can place a call under the trace span or request id of the code that made it. Add the argument to your
  observers. The other four languages already see the caller's context in both callbacks, and the spec now says so.
- **All five languages:** the default `unary_deadline` is `600 s`, as long as `awaiting_response`, instead of `120 s`. A
  model that thinks before it writes can take minutes over one healthy answer; at `120 s` such calls ended as
  `upstream_timeout` while the vendor was still working. `ResilientRetry`'s `max_elapsed` stays `120 s`, so retries stop
  being started after two minutes while one long attempt may finish. Callers that set `unary_deadline` see no change.
- **Breaking, all five languages:** `ClientOptions.retry_policy` replaces `max_rate_limit_retries`,
  `retry_backoff_base`, `retry_backoff_ceiling` and `max_retry_after`. The values are now parameters of the shipped
  `RateLimitRetry`, which stays the default and works as before, except for long hints (next
  entry): only a `429` rate limit is retried, at most 6 times, waiting the vendor's delay hint (`retry-after-ms`, else
  `Retry-After`), else backoff from 0.5 s to 8 s.
  Callers that set none of the four fields need no change.
- **All five languages:** a rate limit whose delay hint is longer than `max_retry_after` (60 s) ends the call at once, as
  `rate_limited` with the hint in `retry_after_seconds`. Until now the retry was sent after 60 s, earlier than the vendor
  allows, so it spent a minute and an attempt on the same refusal. Raise `max_retry_after` to wait longer.
  `ResilientRetry` does the same for a `5xx` with such a hint, which ends the call as `transient`.
- **All five languages:** the backoff without a delay hint uses equal jitter: each wait falls in the upper half of its
  cap (`250`..`500` ms for the first retry with the defaults), so callers that hit a limit together stop retrying in
  step. The random draw is a parameter, so tests and the TCK fix it.
- **Spec, READMEs, docs and site:** the lists of what llm-client leaves out are shorter; the library serves any caller.
  Nothing changes in behaviour: the spec still forbids automatic tool executors, and application control flow stays in
  the caller's code.

### Added

- **Go:** `NewChunkStream(ctx, chunks)` and `NewSpeechStream(ctx, chunks)` make the stream of a provider of your own,
  such as a test double or a provider that wraps another, from an `iter.Seq2` of chunks. The stream reads the sequence
  as it reads the library's own: one chunk at a time, cancelled once `ctx` is done, and `Close` waits for the sequence
  to return. Until now a provider of your own could not stream, and could not have a `SpeechGenerator` at all. A
  `ChunkStream` or `SpeechStream` made without them, such as the zero value, fails every call with `configuration`
  instead of panicking.
- **All five languages:** tool search. A request can offer many tools while only the ones the model needs take room in
  its context. `ProviderTool` has a sixth kind, `tool_search`, with no fields, and the new capability `tool_search` is
  advertised by `anthropic` and `openai`.
  - `ToolDefinition.defer_loading` and `McpServer.defer_loading` keep a tool or a server's tools out of the context
    until the provider's search finds them. Either one without `tool_search` in the request is refused before the
    network with `configuration`: nothing could load it, and OpenAI refuses such a request.
  - Anthropic is sent its BM25 search, which takes a query in words as OpenAI's does. The search and its result come
    back as `provider_tool` blocks, on OpenAI as its `tool_search_call` and `tool_search_output` items.
  - `tool_use` has a new optional field, `namespace`: OpenAI's namespace of a call to a tool its search loaded, which
    OpenAI refuses the call back without. It is kept verbatim, also in a stream (`tool_use_start`), and sent back to
    OpenAI only.
  - Gemini's `generateContent` and OpenRouter's Chat Completions have no tool search, so `gemini`, `openrouter` and
    `openai_compatible` refuse the kind.
  - The live smoke tests have a new check, `tool_search`, on `anthropic` and `openai`.

- **All five languages:** MCP servers as a provider tool. `ProviderTool` has a fifth kind, `mcp`, with a list of
  `McpServer` (`name`, an `https://` `url`, an optional `authorization` and an optional `allowed_tools`). The provider
  connects to each server, lists its tools and calls them itself, in the same call; `anthropic`, `openai` and `gemini`
  advertise the new capability `mcp`.
  - `authorization` is the server's OAuth access token as a `ProviderCredential` of kind `oauth_bearer`, so it prints
    redacted. It is never part of the request's JSON form, so the `request_digest` and a cassette never hold it, and
    two requests that differ only in the token have one digest. A request with a token is built in code.
  - OpenAI is sent `require_approval: "never"`: naming the server is the caller's consent, and `allowed_tools` narrows
    it. Anthropic is sent its MCP beta header, `mcp-client-2026-11-21`. Gemini is asked for its server-side calls, so
    each provider reports the calls as `provider_tool` blocks.
  - A second turn sends the blocks back to the provider they came from, except Gemini's MCP calls, which Gemini
    refuses back.
  - Refused before the network with `configuration`: no servers, a blank or repeated name, a URL that is not `https://`
    with a host, an empty or repeated tool in `allowed_tools`, `allowed_tools` on Gemini, a credential that is not
    `oauth_bearer` or is closed, and Gemini through Vertex AI, which has no MCP servers.
  - The live smoke tests have a new check, `mcp`, against a public MCP server.

- **All five languages:** text to speech. `openai_compatible`, `openrouter` and `gemini` with an API key give out a
  `SpeechGenerator` (`speech_generator()`), which reads a text aloud with the provider's own credential, limiter, retry
  policy, timeouts and observer. `openai` gives none: every model of OpenAI's speech endpoint is deprecated, and the one
  named in their place works only over a live session.
  - A request names the format, `wav`, `pcm` or `mp3`, and may set the voice, instructions on how to speak, the speed and
    `provider_options`. Gemini has no field for the speed, so it is refused there as `configuration` before the network.
  - The answer holds the audio and its media type as the provider states it, with the sample rate of `pcm`. An answer
    without a type, or `application/octet-stream`, gets the type of the format asked for (RFC 9110). An answer of another
    type, without audio, or cut off at Gemini's output limit fails as `parse`.
  - The observer reports the call with the operation `generate_speech`, and the OpenTelemetry packages name it
    `speech_generation` (`generate_content` on Gemini) and count its tokens.
  - The live runner checks a sentence read aloud on `gemini`, `openrouter` and a server of your own
    (`SMOKE_COMPAT_SPEECH_MODEL`).
  - In Go, a provider of your own needs the method `SpeechGenerator`, which the struct `ChatOnly` has.
  - `generate_speech_stream` gives the same audio as it is made, as a stream of `audio` chunks and one `end` chunk
    with the model and tokens. On `openai_compatible` and `openrouter` the audio is the body of the answer as it
    arrives; on Gemini each part of its event stream. Gemini cannot stream `wav`, because its pieces do not join into
    one file, so that is refused as `configuration` before the network. The observer reports the stream as
    `generate_speech_stream`, with the time to the first audio.
- **All five languages:** `provider_options` on every request (`LlmRequest`, `EmbeddingRequest`, `TranscriptionRequest`,
  `ImageRequest`, `SpeechRequest`): settings of the provider, or of your own server, that the request has no field for, by the provider's
  own names. `min_p` and `grammar` for a local server, `service_tier` for OpenAI or the steps of a diffusion model no
  longer wait for a new version of the library.
  - An option adds to the request and never replaces what the library wrote. A key that the request already sets is
    refused as `configuration` before the network, and so is `stream`.
  - In a call that uploads a file, each key is one more part of the form.
  - The request digest, and so a cassette, includes the options. A request without them keeps its digest.
  - Java's `LlmRequest`, `EmbeddingRequest`, `TranscriptionRequest` and `ImageRequest` have one more component in their
    canonical constructors.
- **All five languages:** images. A provider gives out an `ImageGenerator` (`image_generator()`), which makes images from
  a text, or from a text and other images, with the provider's own credential, limiter, retry policy, timeouts and
  observer. The same providers have one as have an `Embedder`.
  - A request can set the size in pixels, or the shape and the size class, the quality, the background, the file format
    and the number of images. What a provider has no field for is refused as `configuration`, before the network.
  - The answer holds the bytes of each image and its media type. An answer without an image fails as `parse`, and a
    prompt the provider refuses as `filtered`.
  - Images to change go to every provider that makes images. On `openai_compatible`, Azure included, they are files in
    a form, the way image servers such as vLLM-Omni and stable-diffusion.cpp take them; an image by URL is refused there.
  - `seed` asks for the same image again. `openrouter` and `openai_compatible` take it, and what it does is up to the
    server. `openai` has no such field and Gemini does not repeat an image, so both refuse it.
  - The observer reports the call with the operation `generate_image`, and the OpenTelemetry packages count its tokens.
  - In Go, a provider of your own needs the method `ImageGenerator`, which the struct `ChatOnly` has.
- **All five languages:** speech to text. A provider gives out a `Transcriber` (`transcriber()`), which turns a recording
  into text with the provider's own credential, limiter, retry policy, timeouts and observer. The same providers have
  one as have an `Embedder`.
  - A request can name the languages spoken and words to expect, describe the recording, and ask for the time of every
    word and for who says what. What a provider has no field for is refused as `configuration`, before the network.
  - An answer without the word times or speakers that were asked for, a transcript cut off at the output limit, and the
    chat answer of a Gemini model that does not transcribe fail as `parse` and are never returned.
  - The recording is sent as `audio.wav` or the like, never under a name of the caller's.
  - The observer reports the call with the operation `transcribe`, and `CallEndEvent` has a new field `audio_seconds`.
    The OpenTelemetry packages count the seconds of audio per model, and the Grafana dashboard shows them.
  - In Go, a provider of your own needs the method `Transcriber`, which the struct `ChatOnly` has.
- **All five languages:** embeddings. A provider gives out an `Embedder` (`embedder()`), which turns texts into vectors
  with the provider's own credential, limiter, retry policy, timeouts and observer. `openai`, `openai_compatible` (Azure
  included), `openrouter` and `gemini` have one; `anthropic`, and `gemini` with `gcp_adc` credentials, have none.
  - Each text gets one vector, in the order sent. An answer with a vector missing, doubled or not finite fails as
    `parse` and is never returned.
  - Nothing is cut or split. A text that is too long fails as `context_exceeded`, and Gemini is asked to refuse it
    instead of cutting it, which `gemini-embedding-001` does anyway.
  - An embeddings answer may be 256 MiB, as may an image or speech answer; the limit for `dispatch`, `transcribe` and
    `list_models` stays at 32 MiB.
  - The observer reports the call with the operation `embed`. The OpenTelemetry packages report its duration and input
    tokens under the names the GenAI conventions give embeddings, and the Grafana dashboard shows them.
  - **Breaking in Go:** the `LlmProvider` interface has the method `Embedder`. A provider of your own without embeddings
    embeds the new struct `ChatOnly`.
  - **Breaking for exhaustive matches:** `Operation` has the new value `embed`.
- **Live tests:** `openai`, `gemini` and `openrouter` embed three texts, compare them, and refuse one that is too long.
- **Live tests:** a server of your own (`compat`) is also checked for embeddings and for speech to text, each when you
  name a model for it. The guide says what Ollama, `llama-server` and LM Studio can do beside chat.
- **All five languages:** an optional OpenTelemetry package in `otel/` that reports every call as a span and as metrics:
  duration, time to the first output, tokens, web searches, each attempt with its status, retry delays and the wait for a
  limiter. It is an observer in a package of its own, so the client gets no new dependency. Prompts, answers and headers
  are never reported. `otel/grafana` holds a Grafana dashboard for their metrics: calls, errors, duration, tokens, rate
  limits, retries and waiting time, by application, provider and model.
- **Releases:** the OpenTelemetry packages are published like the clients, with the same version and tag:
  `descoped-llm-client-otel` on crates.io and PyPI, `@descoped/llm-client-otel` on npm,
  `io.descoped.llm:llm-client-otel` on Maven Central, and `github.com/descoped/llm-client/otel/go` by the tag
  `otel/go/v<version>`. The `Published:` line names them as `Rust OpenTelemetry`, `TypeScript OpenTelemetry`,
  `Python OpenTelemetry`, `Java OpenTelemetry` and `Go OpenTelemetry`. Each requires the client from this release on,
  the first whose attempt event names its provider (and in Go the first whose observer gets the caller's context).
- **All five languages:** an attempt event names its provider and model: `provider` (the profile `id`), `provider_kind`
  and `model`, as the call event already does. An observer shared by several providers could not tell whose rate limit
  it saw, because the call number starts again in each provider. Code that builds an `AttemptEndEvent` itself, such as a
  test of an observer, gives the three new values in Rust, TypeScript, Python and Java.
- **All five languages:** a tool can say whether the provider must hold its arguments to the schema:
  `ToolDefinition.strict`. `openai`, `openai_compatible`, `openrouter` and `anthropic` send the value as it is, and
  `gemini`, which has no such field, refuses `true` before the network. Unset, nothing changes: the OpenAI-family
  adapters decide from the schema, and the others send nothing. Until now a caller could not turn it off, so a host that
  refuses a mix of strict and other tools could not be used with both.
  - **Breaking in Rust:** a `ToolDefinition` literal names the new field. `ToolDefinition::new(name, description,
    input_schema)` is new and does not need it. A Java record pattern of `ToolDefinition` takes a fourth component; its
    constructor with three arguments stays.
- **All five languages:** the provider's own web search and web fetch. `provider_tools` on a request takes `web_search`
  and `web_fetch`, and the provider runs them inside the call, also beside the caller's own tools. Search works on
  `anthropic`, `openai`, `gemini` and `openrouter`, and fetch on all of these but `openai`. Any other combination is
  refused before the network.
  - Both take a limit on uses and a list of allowed or blocked domains; search takes a user location and fetch a limit
    on content tokens. Gemini's tools take no options, so one that is set is refused there.
  - A `text` block carries `citations`: the address, title and cited text of each source, and the part of the text it
    belongs to, counted in Unicode code points in every language.
  - What the provider did is a `provider_tool` block with the provider's own JSON. `to_assistant_message` sends it and
    Anthropic's citations back to that provider, and another provider gets the text alone.
  - `usage.web_search_requests` is the number of searches, where the provider reports it, and `web_search` in
    `list_models` says which Anthropic models can search.
  - **Breaking for exhaustive matches:** `ContentBlock` has the variant `provider_tool`, `FinishReason` has `paused`,
    `ProviderCapability` has `web_search` and `web_fetch`, and `StreamingChunk` has `text_stop`, `citation` and
    `provider_tool`.
  - **Breaking in Rust, Java and Go:** a `text` block has the new field `citations`. A Rust literal of it names the
    field, and a pattern names it or ends in `..`; a Java record pattern takes it as `Text(var text, _)`; Go's
    `TextBlock` can no longer be compared with `==`. Rust literals of `LlmRequest` and `TokenUsage` name their new
    fields, and Java's canonical `LlmRequest` constructor takes `providerTools` last; its builder, `new Text(text)`
    and the `TokenUsage` constructor with three counts stay as they are.
- **All five languages:** two more tools the provider runs itself, in `provider_tools`. `code_execution` runs code the
  model writes, on `anthropic`, `openai` and `gemini`. `file_search` searches files you have given the provider, on
  `openai` and `gemini`. Any other combination is refused before the network.
  - The answer names the container the code ran in (`container_id`). Set it as `container` in the next request, and the
    files are still there. Gemini names none.
  - `file_search` takes the stores to search, a limit on results, and a filter in the provider's own form: a JSON object
    on `openai`, a string on `gemini`.
  - A citation can name a file instead of a page, so `url` is optional, and `file_id`, `container_id` and `page` are new.
  - `code_execution` in `list_models` says which Anthropic models can run code, and `ProviderCapability` has the two new
    values.
  - OpenAI counts the calls of all its tools together, so `max_uses` beside a second provider tool is refused there.
- **All five languages:** computer use. `computer_use` on a request gives the model its provider's own actions on a
  screen, for a `browser`, `mobile` or `desktop` environment, on `anthropic`, `openai` and `gemini`. The model asks for
  clicks, typing and screenshots as `tool_use` blocks; the caller carries them out and answers with a screenshot in
  `media`.
  - `excluded_actions` names actions the model may not ask for, on `anthropic` and `gemini`.
  - A `tool_use` block has the optional `toolset`, the provider's mark of such a call, and `tool_use_start` on a stream
    has it too. `to_assistant_message` sends it back.
  - A `tool_result` has the optional `data`, a JSON object with a provider's own fields, such as the safety checks a
    person has accepted on `openai` and `gemini`, or the open tabs on `anthropic`. The library never accepts a safety
    check itself.
  - What a provider cannot be sent is refused before the network: a `mobile` environment on `anthropic`,
    `excluded_actions` on `openai`, `tool_choice: none` on `gemini`, `data` on `openai_compatible` and `openrouter`
    and in an error result on `anthropic`, and any answer but one screenshot to a computer call on `openai`.
  - **Breaking for exhaustive matches:** `ProviderCapability` has the new value `computer_use`.
  - **Breaking in Rust and Java:** code that builds or matches a request, a tool use, a tool result or a
    `tool_use_start` chunk field by field gets the new fields. `LlmRequest::new`, Java's request builder and the shorter
    Java constructors of the other three work as before.
- **Live tests:** `anthropic`, `openai` and `gemini` take a screenshot through computer use and name its color.
- **Live tests:** `anthropic`, `openai`, `gemini` and `openrouter` search the web and send the answer back for a second
  turn, and all but `openai` fetch a page. All but `openrouter` run code, and `anthropic` and `openai` go
  on in the same container.
- **All five languages:** a tool result can hold images and PDFs, such as a screenshot: `tool_result` has the new field
  `media`, a list of `image` and `document` blocks sent after the text. `openai` and `gemini` take both, `anthropic` takes
  both unless the result is an error, and `openrouter` takes images. Anything else is refused as `configuration` before
  the call: OpenAI's Chat Completions API, for one, accepts an image there but does not show it to the model. The live
  tests of the four vendors let a tool give a picture.
  - **Breaking in Rust and Java:** code that builds or matches a tool result field by field gets one more field
    (`media`). `ContentBlock::tool_result` and the three-argument `new ContentBlock.ToolResult(...)` work as before.
- **All five languages:** images and PDFs as input. A user message takes the new content blocks `image` and `document`
  beside its text, each with the bytes as base64 or a public address (`MediaSource`). They work on every provider kind.
  - Two forms a provider does not take are refused before the network: a PDF by address on `openai_compatible`, and an
    image by address on Gemini with `gcp_adc` credentials. So are images and PDFs outside a user message, and a document
    that is not a PDF.
  - A document can carry a filename. Anthropic shows it to the model as the title; OpenAI requires one, so
    `document.pdf` is sent when there is none.
  - **Breaking for exhaustive matches:** `ContentBlock` has two more variants.
- **Live tests:** `anthropic`, `openai`, `gemini` and `openrouter` ask about an image and a PDF sent in one message.
- **All five languages:** reasoning through OpenRouter and the Chat Completions dialect. Both dropped it: a caller never
  saw the model's thinking and could not send it back, although the adapters advertise `multi_turn_reasoning`.
  - `openrouter`: the reasoning text is a `thinking` block (`thinking_delta` on a stream), and OpenRouter's
    `reasoning_details`, which it requires back unmodified during tool use, are one opaque `encrypted` value that
    `to_assistant_message` carries and the next request sends.
  - `openai_compatible`: `reasoning_content` (DeepSeek) or `reasoning` (vLLM) is a `thinking` block. The new profile
    field `reasoning_field` names the message field that takes it back (`reasoning_content`, which DeepSeek requires in
    a conversation with tools, or `reasoning`). Unset, none is sent, because some servers refuse a field they do not
    know.
- **Breaking in Rust and Java:** `ProviderProfileParams` has the new field `reasoning_field` (Java `reasoningField`), so
  a Rust struct literal names it and Java's canonical record constructor takes it after `deployment`. Rust's
  `ProviderProfileParams::new` and Java's builder are unaffected.
- **Breaking for exhaustive matches, all five languages:** `ReasoningEffort` has the levels `xhigh` and `max`, which
  OpenAI, Anthropic and OpenRouter document (Gemini documents `xhigh`). The level goes to the vendor as it is, and a
  level the model does not have surfaces as the vendor's `400`.
- **Live tests:** `anthropic`, `openai`, `gemini` and `openrouter` run a forced named tool and a streamed tool loop of
  several rounds over MCP-style tools, with a failed result and a tool without arguments.
- **Spec and tool guide:** a forced tool means at least that tool is called; a model may call others beside it, and some
  models refuse a forced tool with a `400`. New cases pin what `extract_coerced_response` returns then, and its two
  errors. The behaviour is unchanged.
- **Live tests:** `openrouter` runs the extra checks the direct vendors run, prompt caching apart.
- **TCK and spec:** the test server can close a connection before the answer or before its body is complete
  (`break_connection`). The spec now says what all five languages do: an answer cut off on the wire is an `http` error,
  also when its last event had arrived, and a `POST` is sent once per attempt. New cases also pin the order of the
  pre-flight checks, SSE input split inside a character, and an `AimdLimiter` pause that ends.
- **TCK:** a scenario that checks the request states the whole JSON body (`expect_request.body`), so a field that is
  missing, different or not expected fails. It replaces `body_contains` and `body_absent_keys`, which missed a field
  nobody had listed. New cases cover each form of `tool_choice`, strict and non-strict tools, replayed tool calls with a
  failed result, replayed Anthropic thinking, `top_p`, `top_k` and `json_schema`. The spec states how `tool_choice` and
  `json_schema` are written for each vendor.
- **TCK:** a report lists the cases a language cannot express under `not_applicable`, and the gate compares that list
  with the one in `tck/manifest.json`, which states the reasons. Rust and TypeScript reported such cases as passed.
  `not_applicable` replaces `skipped`, which was always empty. An expected error states every field a caller reads, and
  an abandoned stream expects the outcome `abandoned`.
- **TCK:** a streaming scenario lists exactly the chunks the caller receives, before an error too (`expected.chunks`).
  It replaces `min_chunks` and `max_chunks`, which only bounded their number. The spec states the sequence.
- **TCK:** scenarios can close the provider during a call (`client_options.close_after_ms`); a `307` on a stream and a
  `308` are refused like a `302` (RFC 9110 §15.4).
- **TCK:** every Gemini error status Google documents for `generateContent` is a wire scenario (`400` `INVALID_ARGUMENT`
  and `FAILED_PRECONDITION`, a key Gemini does not accept, `403`, `404`, `500`, `504`, and a `500` inside a stream), in
  the `google.rpc.Status` shape, with the text captured live for the unknown model and the bad key. Every runner now
  compares the `message` of a `status` error when a scenario states it, as it already compared the `detail` of a
  `transient` error, and the wire scenario schema refuses any other key in `expected.error`.
- **TCK:** the rules for an MCP server's token have cases of their own. A digest case gives a request's servers tokens
  in code (`mcp_authorization`) and checks that the request keeps its canonical JSON and digest, and that neither its
  JSON form nor its formatted forms in each language hold a token, which they show as `<redacted:oauth_bearer>`. A wire
  scenario can close a server's credential before the call (`closed: true`), and a new case refuses such a request
  with `configuration` before the network. Another refuses `generate_speech_stream` on a closed provider the same way.
- **All five languages:** a pluggable retry policy and limiter. A `RetryPolicy` decides whether a failed attempt is
  tried again; an optional `ClientOptions.limiter` admits each attempt. Both are vendor- and model-neutral: each adapter
  reads its vendor's delay hint and the reason of a `429` into the typed error first. Shipped: `RateLimitRetry` (the
  default), `ResilientRetry` (opt-in: also `5xx`, overload and transport errors before a `2xx` head, bounded by
  `max_elapsed` and by a retry budget shared by every call that uses the policy: 500 tokens, 5 per retry of a `5xx` or
  transport error, 1 back for each success, so a vendor's background rate of overload answers is retried indefinitely
  while an outage fails calls at once after 100 retries), `NoRetry`, and `AimdLimiter`, an additive-increase,
  multiplicative-decrease concurrency limit per profile and model that starts open at 64, is cut only by a `429` rate
  limit (a `5xx` reports the vendor's shared capacity, which the caller's concurrency does not move) and pauses for a
  vendor's delay hint. It never goes below 2 attempts at a time unless the caller sets `min_limit` to 1. Its rules are
  the public, clock-driven `AimdCore`. A policy may keep state across calls through
  `on_success`, called once for each attempt that gets a `2xx` head. A caller may pass its own policy or limiter;
  nothing is retried after a `2xx` head, and `cancelled`, `3xx` and pre-flight refusals are never retried. The TCK pins
  the plug-in points too: a scripted policy and a recording limiter check the exact `RetryContext`, `acquire` and
  `release` sequence in every language.
- **All five languages:** `rate_limited` carries `reason`: `rate`, `quota` (the account's credit or spend limit) or
  `limiter` (the caller's limiter refused). It is a field, not a new error kind, so code that switches on the kind keeps
  working. `AttemptEndEvent` gains `queued_ms` when a limiter is set.
- **Live smoke tests, all five languages:** every target calls with `ResilientRetry` and prints one line per HTTP
  attempt (status, time, and the wait of a retried one) and one per call; the summary gives each target's median and
  slowest call, its attempt statuses and its retries. A live load probe (`tck/live_load.py`, `just load`, Rust only)
  runs pools of callers that share one provider, without and with an `AimdLimiter`, and reports outcomes, statuses,
  retries, latency percentiles, limiter queue times and the limit it ended on. `--repeats` alternates the two limiter
  settings and swaps their order on each repeat, so both meet the vendor in the same state; `--stream` streams each call
  and reports the time to the first output chunk.
- **TCK:** `wire/anthropic/err-429-zero-retries-caller-paces` pins a `RateLimitRetry` with `max_retries` 0: the first
  `429` returns `rate_limited` at once, and the observer gets the status, `Retry-After` and `anthropic-ratelimit-*`
  headers. Wire scenarios accept `client_options.retry_policy`. The spec and the retries guide describe pacing calls
  with the caller's own limiter.
- **TCK:** cassette replay vectors in `cassette-digest.json`, run by all five languages against `ReplayProvider` loaded
  from the cassette's JSON form: per-digest FIFO order with each response, opaque values included, replayed exactly as
  recorded; the `internal` miss; `dispatch_stream` refused as `capability_unsupported` and `list_models` as
  `configuration`; cancellation checked first and `configuration` after close. Further cases pin strict loading: an
  unknown key on the cassette, an entry or a response, an unknown finish reason, a negative token count, and an unknown
  capability. The spec now states that loading refuses such a cassette. The hand-written replay checks in the runners
  that these cases replace are gone.
- **TCK:** wire cases for the two Gemini auth rows of the spec's table that no case dispatched:
  `wire/gemini/vertex-gcp-adc-streaming-path-and-bearer` (the Vertex project/location publisher path with `alt=sse`, the
  access token only as `Authorization: Bearer`) and `wire/gemini/developer-oauth-bearer-unary` (an `oauth_bearer` token
  as `Authorization: Bearer`, never `x-goog-api-key`).
- **TCK:** `validate_dialect` vectors for each disallowed keyword, an unsupported format, an external and an unresolved
  `$ref`, `minItems: 2`, both limits and their boundaries, and `properties` under a node without `type`; the `$ref`
  cycle vector now pins its path, and three vectors pin which violation comes first (property names written out of
  order, a name outside the BMP, `$defs` names). Wire cases `err-blank-tool-name`, `err-compat-unsupported-top-k` and
  `err-openrouter-unsupported-top-k`. `request-decoding.json`, a new vector file: a request whose `tool_choice` or
  `response_format` carries a key its kind does not define is refused, unit variants included. `model-routing.json`
  cases take an `operation` (default `resolve_model_route`), with two `refuse_ambiguous_routes` cases, as the spec
  already said the file covers.
- **Spec:** the list of what is refused before a request names whitespace-only tool names and `prompt_caching`. A
  non-finite `temperature` or `top_p` is refused before any request, and the walk order of `validate_dialect` is stated
  (code-point order of property and `$defs` names).
- **TCK:** `sse-parser.json` cases built by a `generated` field (fed in 64 KiB pushes, with an expected error required
  to come from a push): an oversized line that never ends, so the 1 MiB line cap must hold while a line is read and not
  only at its terminator or EOF, and the 32 MiB event cap from both sides.
- **TCK:** `wire/openai-responses/err-request-deadline-slow-body` pins that `unary_deadline` bounds the full body read
  and not only the wait for headers: the headers arrive at once and the body stalls halfway.
- **TCK:** `wire/openai-responses/unary-incomplete-content-filter-tool` and `streaming-incomplete-content-filter-tool`,
  the same incomplete reply cut by `content_filter` in unary and streaming mode.
- **TCK:** `wire/openai-chat/unary-content-filter-with-tool-call` and `streaming-content-filter-with-tool-call`, one
  Chat reply with a complete tool call and `finish_reason: "content_filter"` in both modes.
- **TCK:** `wire/openai-responses/err-stream-error-event-context-exceeded` and
  `err-stream-error-event-context-exceeded-by-message`, the first wire cases with a Responses mid-stream `error` event.
- **TCK:** `wire/openai-responses/err-stream-error-event-without-message`, `err-context-exceeded-400-empty-code`, and
  the pair `unary-incomplete-truncated-args-tool` / `streaming-incomplete-truncated-args-tool`.
- **TCK:** the runner knob `drop_after_ms`, which abandons a call through the language's native task cancellation (a
  dropped future in Rust, a cancelled task in Python, an interrupted thread in Java, the `AbortSignal` in TypeScript,
  the context in Go), with the wire cases `err-dropped-dispatch-reports-cancelled` and
  `err-dropped-dispatch-stream-reports-cancelled`.
- **TCK:** `NaN`, `Infinity` and `-Infinity` are named as malformed JSON and pinned in every language:
  `vectors/aggregator/err-invalid-tool-args-non-finite`, `wire/openai-chat/err-unary-tool-args-non-finite` and
  `wire/anthropic/err-unary-tool-input-non-finite`.
- **TypeScript and Python:** `parse_json` (`responseParseJson`) refuses a number that overflows a double (`1e400`) with
  `parse` instead of returning `Infinity` or `inf`, as Rust, Java and Go already did and as vendor JSON already is; TCK
  vector `vectors/response-helpers/parse-json-err-number-overflows-double`.
- **Python:** a request map with a `NaN` or infinite `sampling.temperature` or `sampling.top_p` is refused as
  `configuration`, as in TypeScript.
- **Python:** a native `task.cancel()` (from `asyncio.timeout`, a `TaskGroup` or `wait_for`) that lands while a call
  made with a `CancellationToken` finishes is no longer swallowed, so the call can no longer return normally after its
  task was cancelled; one that lands while the token's cancellation drains the in-flight work stays
  `asyncio.CancelledError` instead of becoming `LlmProviderError.cancelled`.
- **Python:** more than 100 concurrent calls on one provider are all sent. The httpx client had a hidden 100-connection
  cap, and a call past it failed as `upstream_timeout` without being sent; like the other languages, there is now no
  client-side cap.
- **Python:** a request that cannot be encoded (a lone surrogate in a text, a tool input or a tool error output, `NaN`
  in sampling or a tool input, a non-JSON value in a tool input) or a base URL httpx refuses when it builds the request
  (a malformed IPv6 literal, an `xn--` label that is not IDNA) is refused as `configuration` before any network call
  instead of escaping as `UnicodeEncodeError`, `ValueError`, `TypeError` or `httpx.InvalidURL`; Chat Completions and
  Responses no longer write `NaN` into a replayed tool call's `arguments`, nor send a lone surrogate there escaped as
  `\ud83d`. The adapters encode the body themselves, so only an encoding failure becomes `configuration`; any other
  fault while a request is built surfaces as itself. `request_digest` refuses a lone surrogate as `internal`, as it
  already did for `NaN`.
- **Python:** every error class (`LlmProviderError`, `ProfileError`, `ModelRouteError`, `AggregatorError`,
  `CoercionError`, `DialectViolationError`, `SseParseError`) survives `pickle`, `copy.copy` and `copy.deepcopy` with its
  detail, so one failed call in a `ProcessPoolExecutor` worker reaches the parent as that error instead of breaking the
  pool.
- **Python:** a provider closed while a call waits out a `429` makes that call fail as `configuration` ("provider has
  been closed"), with or without a key; a keyless loopback provider raised httpx's bare `RuntimeError`.
- **TCK:** credential refusals now pin that the error never echoes the refused secret (`expected.must_not_contain` on
  refusal cases, checked against the error's message, string and debug forms in every runner), and that a key with DEL,
  NUL or TAB, and a blank `oauth_bearer` token, are refused.
- **Python:** the credential vectors also check that `pickle`, `copy` and `deepcopy` of a credential fail with
  `TypeError`, and that every format spec gives `<redacted:kind>`.
- **TypeScript, Java:** tests read the secret bytes after a close. TypeScript records the zero-fill of each provider's
  own copy on `close()` and `[Symbol.dispose]()` for all seven factories; Java checks that the credential's box and each
  provider's own copy are all zeros after close, for every adapter and auth-header branch.

### Fixed

- **Java:** `ProviderProfile` validation no longer takes time quadratic in the length of a deployment with a long
  inner run of White_Space.
- **TypeScript:** `ProviderProfile` validation no longer takes time quadratic in the length of a deployment with a long
  run of whitespace or a base URL with a long run of `/`.
- **TypeScript:** a `Limiter` whose `acquire` throws an `LlmClientError` synchronously ends the call with that error, as
  a rejected promise does, instead of `internal`.
- **TypeScript:** `ClientOptions.capabilitiesOverride` that is not a `Set` (such as `null` from untyped code) fails as
  `configuration` instead of being read differently by each adapter.
- **TypeScript, Python, Java and Go:** every operation builds its request inside the attempt, once the limiter has
  admitted it, as the [attempt loop][spec-0.2.0-attempt-loop] says: the URL, the headers and the body
  encoded to bytes. Text that is not [well-formed][spec-0.2.0-sampling-rules], such as a lone
  surrogate or bytes that are not UTF-8, now gives the same error on every operation and in every language: a limiter
  that refuses the attempt answers first with `rate_limited` (`limiter`), and an admitted attempt fails as
  `configuration`, sends nothing and releases its permit with that error. Until now TypeScript, Java and Go encoded the
  body of `openai_compatible` and `openrouter` chat, `embed`, `generate_image`, `transcribe`, `generate_speech` and
  `generate_speech_stream` before admission, and Python that of images, speech and speech to text; Go checked the text
  of every operation in pre-flight; and a model name in a Gemini URL, or an Azure deployment or API version, failed
  before admission everywhere. The pre-flight checks stay before the first attempt, a multipart body keeps one
  boundary for all attempts of a call, and the bytes on the wire are the same. In Java, `dispatch` and
  `dispatch_stream` of `openai`, `anthropic` and `gemini` put their body together before the first attempt again, so
  `provider_options` that cannot be merged are refused pre-flight there too, before the limiter is asked; each
  attempt writes only the token of each MCP server into the place the body keeps for it. TypeScript now writes a lone surrogate in JSON inside
  a string as it is, as Python and Java do, so the encoding of the body refuses it, and tool arguments read from a
  vendor's answer no longer fail as `configuration` on one. Rust is not affected: a Rust `String` cannot hold such
  text.
- **TypeScript, Java and Go:** an MCP server's `authorization` is read at every attempt of a call, as the
  [spec][spec-0.2.0-request-types] says. A credential the caller closes during the call,
  such as while it waits to retry a `429`, ends the call as `configuration`, and that attempt is not sent. Until now
  the token was written into the body once per call, so a retry sent the token of a closed credential. Python already
  did this, and in Rust the request owns the credential, which has no close. The bytes on the wire are the same.
  On `dispatch` and `dispatch_stream` of `openai`, `anthropic` and `gemini`, a body that cannot be encoded (in Java,
  built) now fails inside the attempt too, as in Python: the limiter admits that attempt and gets its permit back with
  the error, and the observer reports no attempt for it, because nothing was sent.
- **Python:** no error of a call holds a secret where a crash reporter can find it.
  - An MCP server's token is written only when the body is encoded for an attempt. The body that `dispatch` and
    `dispatch_stream` keep while they wait holds it as `<redacted:oauth_bearer>`, so a reporter that records the local
    variables of each frame no longer sends the token on every failed call. The bytes on the wire are the same. A
    credential closed before an attempt is written, such as before a retry, ends the call as `configuration`, and that
    attempt is not sent.
  - A transport failure or timeout no longer chains the `httpx` error as its cause or context. That error kept the
    request, with its `Authorization` header and its body.
- **TypeScript:** `embed` decodes the request before any HTTP call, as `transcribe`, `generateImage` and
  `generateSpeech` do. A request with an unknown key, such as `dimension` for `dimensions`, was sent without it, and one
  with no `inputs` threw a plain `TypeError`; both now fail with `configuration` and nothing is sent.
- **Go:** `StreamAggregator.Push` refuses a `message_delta` chunk whose finish reason is a pointer, such as
  `&FinishReasonEndTurn{}`, with the same error as a pointer chunk (`parse` through `CollectStream`). Until now it was
  kept, and `Finalize` dropped a tool call that was still open and returned the answer, instead of failing with
  `unterminated_tool_use`.
- **All five languages:** a prompt that is too long for a model served by vLLM fails as `context_exceeded`. It was
  reported as `status`, because vLLM gives every refused request the same error type.
- **Rust and Python:** a request read from JSON may hold `null` for any optional field, which counts as absent, as in the
  other languages. Rust refused it for lists, `response_format`, `sampling` and `prompt_caching`, and Python for
  `prompt_caching`.
- **All five languages:** `dispatch` on `anthropic` leaves out a tool call that `max_tokens` cut off, as a stream
  already did. Anthropic sends such a call with the fields it had finished and no sign that the others are missing, so
  a caller could run a tool with half its input.
- **All five languages:** a tool call that a content filter cut off on `openai_compatible` or `openrouter` is left out
  and the answer is `filtered`, instead of failing with `parse`.
- **All five languages:** a stream from `openai` puts a line break between the parts of a reasoning summary, as
  `dispatch` does. Until now it ran them together.
- **TypeScript, Python, Java and Go:** a `thinking` block that holds only another provider's signature is not sent to
  `openai` as an empty `reasoning` item. Rust already left it out.
- **TypeScript:** a retry policy whose `decide` returns a promise ends the call with `internal`. Until now the promise
  was read as `stop`, so an `async` policy never retried and nothing said why.
- **Rust:** an `http` error names what went wrong, such as an unknown host, a refused connection or an untrusted
  certificate. Until now it said only "error sending request".
- **All five languages:** a Gemini answer that stopped at the token limit of one request before it was complete
  (`finishReason: "CONTINUATION"`) has the finish reason `max_tokens` instead of `filtered`.
- **All five languages:** an Anthropic answer that stopped in the middle of the provider's own tool calls (`stop_reason:
  "pause_turn"`) has the finish reason `paused` instead of `filtered`, and can be sent back as the last message, which
  continues it.
- **All five languages:** an Anthropic stream reports the input tokens of its last usage report. It kept the count from
  the start of the answer, which leaves out what the provider's own tools read during it.
- **All five languages:** Gemini's `input_tokens` include the tokens its own tools put into the prompt
  (`toolUsePromptTokenCount`).
- **All five languages:** text blocks that follow each other directly in an Anthropic or OpenAI Responses stream stay
  separate blocks, as they are from `dispatch`. They were joined into one.
- **All five languages:** an OpenAI response that failed is an error. It was returned as a successful answer with the
  finish reason `filtered`, so a server fault looked like a content filter. It now fails with the error OpenAI names:
  `server_error` is `transient`, `rate_limit_exceeded` is `rate_limited`, any other code is `status` with the code and
  message. In a stream, the chunks that had arrived stay delivered. Code that looked for `filtered` with the reason
  `response.failed` now gets the error instead.
  message. In a stream, the chunks that had arrived stay delivered.
- **All five languages:** an Anthropic answer cut off because the context window was full (`stop_reason:
  "model_context_window_exceeded"`) ends with `max_tokens`, as Anthropic describes it; it was `filtered`, which reads as
  a refusal. A refusal category without a `SafetyCategory` of its own, such as `reasoning_extraction`, is `other` with
  its name; it was `safety`, and the name was lost.
- **All five languages:** a tool call whose arguments are the JSON value `null` has the input `{}`, in `dispatch` and in
  a stream. Some hosts send `null` for a tool that takes no arguments. Over Chat Completions the whole response failed
  with `parse`; over Responses the call was dropped without an error.
- **All five languages:** an error from the provider behind OpenRouter says what the provider said. OpenRouter's own
  message is only `Provider returned error`; the provider's text, in `error.metadata.raw`, now follows it. Before, a
  refused `tool_choice` and an invalid tool schema read the same.
- **All five languages:** OpenRouter errors follow its documentation. A `502` is `transient`, also without
  `metadata.provider_name`; it was `configuration`, so `ResilientRetry` did not retry a provider that was down. A
  `metadata.error_type` of `context_length_exceeded` is `context_exceeded`, and a `403` with `content_policy_violation`
  or `refusal` is `filtered`; all three were `status`. A `200` answer whose choice carries an `error`, sent when the
  provider fails after part of the answer, fails with that error; `dispatch` returned the partial answer as a response.
- **Python:** a Chat Completions error object in a `200` body or a stream that reports a too long prompt only in its
  message is `context_exceeded`, as a `400` response is. **Rust and TypeScript** no longer read that message when the
  error's `code` is another status.
- **All five languages:** a Chat Completions or OpenRouter answer cut off by `max_tokens` keeps its last tool call when
  the call's arguments are a complete JSON object, and drops it otherwise, the same for `dispatch` and a stream. Rust,
  Python and Java dropped a complete call from a stream; Rust, TypeScript and Java returned a call with empty arguments
  when the cut came right after its name; Go and Python dropped an earlier call without arguments from a unary answer.
  Malformed arguments of an earlier call now fail as `parse` in `dispatch` too, as in a stream.
- **Java:** a stream that ends with a vendor's error event delivers the chunks that came before it, then throws the
  error. When the text and the error arrived in one network read, the text was lost.
- **All five languages:** a Gemini `429` for a spent daily quota (a `google.rpc.QuotaFailure` violation whose `quotaId`
  contains `PerDay`) or for a model without quota on the caller's tier (`quotaValue` `"0"`) is `rate_limited` with
  `reason: "quota"` and returns after one attempt, instead of being retried six times as a rate limit. A Gemini
  per-minute rate limit is retried after the delay Gemini gives in the body's `google.rpc.RetryInfo.retryDelay` (rounded
  up to whole milliseconds) when no `Retry-After` header gives one; the daily quota's `"1s"` is ignored. The hint
  reaches the retry policy, the limiter and `retry_after_seconds` as a header's does. Neither rule reads the message
  text.
- **All five languages:** a call refused by one of OpenRouter's per-minute limits (free models, and new accounts on some
  paid models) waits until the limit resets, at the next full minute. OpenRouter states the reset in the error body and
  sends no `Retry-After`, so the retries ended after at most 24 seconds and the call usually failed. `body_delay_hint`
  takes the current time for this.
- **All five languages:** OpenAI's `429` codes `api_key_spend_limit_exceeded` and `organization_usage_limit_exceeded`
  are `rate_limited` with `reason: "quota"` and are not retried: waiting a few seconds does not raise a limit.
- **All five languages:** an attempt that waits in `AimdLimiter` when another answer pauses the key is admitted when the
  pause ends. It waited for the end of its own `max_queue_wait`, `60 s` by default, however short the pause.
- **TypeScript, Python, Java and Go:** a provider closed while its call waits in the limiter sends nothing more and the
  call ends as `configuration`. TypeScript and Go sent the request, Java ended as `http` and Python raised a
  `RuntimeError`. Every language now builds a request, its key included, only once the attempt is admitted.
- **Python and Java:** an integer in vendor JSON that no finite double can hold is refused like `1e400`, as `parse` or
  invalid tool arguments.
- **Rust:** `Duration::MAX` as `unary_deadline` or `stream_idle` no longer panics.
- **Go:** a tool schema or tool value that contains itself is an `internal` error again instead of a stack overflow that
  ends the process.
- **All five languages:** a rate limit reported inside a stream carries the `reason` its event gives, as a `429`'s body
  does. An Anthropic `rate_limit_error` with `details.error_code` `enforced_spend_limit_reached` is `quota` instead of
  `rate`, and an OpenAI Responses `error` event or a Chat Completions error object with a quota code such as
  `insufficient_quota` is `rate_limited` with `reason: "quota"` instead of `status` `400`.
- **Spec, guide and Python README:** `AimdLimiter`'s default `initial_limit` is `64` and does not follow a `max_limit`
  the caller sets: a `max_limit` below `64` needs an `initial_limit` too. The text said it starts at `max_limit`; the
  `configuration` error now says so as well.
- **TypeScript:** `null` for a count, `random` or a decrease factor of the shipped policies and limiter is refused with
  `configuration` instead of read as the default.
- **TypeScript:** a Gemini `retryDelay` with more digits than a protobuf duration can have is refused before it is
  parsed as a number, so a hostile body costs no large-integer work. The result is the same.
- **Go:** refilling a `ResilientRetry` budget whose capacity is near the largest `int` no longer overflows to a negative
  count, and the methods of a zero `ResilientRetry` no longer panic: it never retries.
- **Python:** a cancellation raised inside a policy's `on_success` closes the response and reports the attempt once.
- **All five languages:** an error event Gemini sends inside a stream after its `2xx` head (`{"error": {"code": 503,
  "status": "UNAVAILABLE", …}}`) ends the stream with the typed error that body gives, such as `transient` `503` with
  detail `UNAVAILABLE: …`, instead of a `parse` error about a missing finish reason. It is not retried.
- **All five languages:** a `transient` error's `detail` no longer repeats the HTTP status, which is a field of its own:
  a Gemini `503` read `transient upstream error (503): 503: 503: The model is overloaded…` and now reads `transient
  upstream error (503): UNAVAILABLE: The model is overloaded…`. A Gemini error names its status (`UNAVAILABLE`) instead
  of its numeric code, as Anthropic names its error type and OpenAI its error code. The same holds on every other path
  that builds a transient error: OpenRouter `408` and `502` (the message), OpenAI Chat error bodies, OpenAI Responses
  stream errors (the code, else the type) and Anthropic stream errors (the type). The TCK pins the text on each of them.
- **TypeScript, Python, Java, Go:** OpenAI Chat error bodies and OpenAI Responses stream errors are classified as Rust
  classifies them: type `api_error` is transient `500` and `overloaded_error` (or code `overloaded`) transient `529` in
  every language, a numeric `code` is the only status read (a `status` field is not), and Go no longer treats a string
  code `server_error` as transient in OpenAI Chat errors. New TCK cases pin each rule.
- **Live smoke tests, all five languages:** the `sampling` check gives each call `1024` output tokens instead of `64`; a
  thinking model spent the smaller budget on thoughts and returned empty text.
- **All five languages:** a `429` for spent credit or a spend limit (OpenAI `insufficient_quota` and the spend-limit
  codes, Anthropic `enforced_spend_limit_reached`) is no longer retried six times: it cannot succeed until the account
  changes. It returns `rate_limited` with `reason: "quota"` after one attempt. TCK cases
  `wire/openai-responses/err-429-insufficient-quota-not-retried` and `wire/anthropic/err-429-spend-limit-not-retried`.
- **All five languages:** Azure's `retry-after-ms` delay hint is honoured (it wins over `Retry-After`) and reaches the
  observer through the safe header allowlist. TCK case `wire/openai-chat/azure-retry-after-ms-honoured`.
- **All five languages:** `reasoning: none` on kind `gemini` is refused with `configuration` before the network. It was
  sent as `thinkingConfig.thinkingLevel: "NONE"`, a value the Gemini API does not have, so every model answered `400
  INVALID_ARGUMENT`; no Gemini thinking level turns thinking off. Leave `reasoning` unset for the model's default, or
  use `minimal`. TCK case `wire/preflight/err-gemini-reasoning-none`.
- **All five languages:** Gemini tool declarations send the caller's `input_schema` verbatim as
  `functionDeclarations[].parametersJsonSchema`. It went out as `parameters`, which takes only Google's OpenAPI subset:
  the live API refused any schema with `additionalProperties` (`400 Invalid JSON payload ... Unknown name
  "additionalProperties"`), so tool calls failed on Gemini with a strict schema. TCK case
  `wire/gemini/tools-send-parameters-json-schema`.
- **TypeScript, Python, Java and Go:** a string that is not well-formed Unicode (a lone UTF-16 surrogate in TypeScript,
  Python and Java, bytes that are not UTF-8 in Go) is refused with `configuration` before the network ("Well-formed
  text"), wherever it would go: the body, JSON inside a string, a URL path segment such as the Gemini model or the Azure
  deployment, and the Azure `api-version`. TypeScript sent it as a `\ud800` escape, Java and Go replaced it with `?` and
  U+FFFD, and Python raised a bare `UnicodeEncodeError` for the URL; Rust's `String` cannot hold it. A list-models page
  whose body is not UTF-8, or whose cursor holds a lone surrogate, fails with `parse` instead of the cursor being sent
  back changed (TypeScript and Go decoded the page leniently; Go's JSON decoder turns the escape into U+FFFD, so Go
  reads the cursor from the raw body) or failing as an error outside the library (TypeScript's `URIError`). Pinned by
  each language's own tests: a JSON fixture cannot carry such a string into every language.
- **TypeScript, Python, Java and Go:** JSON that goes into a string value of a vendor's wire (a replayed tool call's
  `arguments` on OpenAI Responses and Chat Completions, the `{"error": output}` wrap of an error tool result, and the
  `tool_use_delta` the Gemini adapter makes from a whole `functionCall.args`) is written in one form in every language:
  no whitespace, keys sorted by code point at every level, non-ASCII text as itself and control characters as short or
  lowercase escapes. Python wrote `{"city": "Oslo"}` with spaces and in the order received, TypeScript and Java kept the
  order received (Java with uppercase escape hex), and Go escaped U+2028 and U+2029, so the same conversation went out
  as different bytes. TCK cases `wire/openai-responses/replay-tool-arguments-canonical-json` and
  `wire/openai-chat/replay-tool-arguments-canonical-json`, the first wire cases that replay tool calls and tool results
  on OpenAI.
- **TypeScript:** a vendor integer written with a fraction or an exponent (`"completion_tokens": 12.0`, `1e2`) is no
  longer read as an integer. `JSON.parse` gives `12.0` the same value as `12`, so TypeScript reported 12 tokens where
  Rust, Python, Java and Go report the count as unreported. Integer fields are now read with the written form
  `JSON.parse` exposes; TCK wire case `wire/openai-chat/usage-counts-written-with-fraction-or-exponent-unreported` pins
  it in every language. Only vendor bodies and SSE data are read this way, and only whole numbers are recorded: tool
  arguments and the text `responseParseJson` reads are parsed as before. A runtime without `JSON.parse` source text
  access fails with `configuration` when a provider is built, before any request, instead of when the package is
  imported.
- **TCK server:** verification is strict. The method matches case-sensitively; a header or query key sent twice, a
  malformed or non-UTF-8 query escape, or whitespace before a header's colon fails; a `delay_ms` or `delay_headers_ms`
  that is not a non-negative integer fails the scenario instead of meaning no delay; the request body must be UTF-8 JSON
  in the RFC 8259 grammar (`064`, `64.`, `\u+041` and duplicate keys are refused); numbers compare exactly, so an
  integer never matches `64.0`, and fixtures' numbers are served as written. An empty `stream_chunks[].data`, which
  framed as the HTTP last-chunk, is refused by the schema and the server.
- OpenRouter error metadata whose `reasons` or `provider_name` is JSON `null` now counts as absent in every language: a
  `403` with `reasons: null` is `status`, not `filtered`, and a `502` with `provider_name: null` is `configuration`, not
  `transient`. Rust, Java and Go read a `null` as present.
- A vendor usage count above `2^53 - 1`, outside the I-JSON interoperable range (RFC 7493 §2.2), is unreported in every
  language, as TypeScript already treated it; Rust, Python, Java and Go reported it. A total of several counts
  (Anthropic `input_tokens`, Gemini `output_tokens`) above `2^53 - 1` is `2^53 - 1` in every language; TypeScript
  rounded it and the others returned it exactly.
- A `base_url` with Unicode `White_Space` anywhere in it, or a C0 control or DEL, is refused as `invalid_base_url` in
  every language; it is never trimmed. Rust refused only edge whitespace and percent-encoded the rest, Go refused only
  edge whitespace, and TypeScript, Python and Java accepted inner non-ASCII whitespace such as U+3000. A blank Azure
  `api_version` or `deployment` is one that is empty or `White_Space` only: Java read U+3000 as not blank, TypeScript
  U+0085. Profile vectors now also pin a plain fragment and a `.` deployment.
- `resolve_model_route` and `refuse_ambiguous_routes` count competing profiles as profiles, not as ids, in every
  language: two distinct profiles that share an id and both serve a model are `ambiguous_provider`, with that id listed
  once. Every language used to merge them into one route. The spec now also states that one profile binding two
  canonical models (an alias of one is the id of another) is `ambiguous_provider`, as every language already did, and
  two routing cases pin both.
- **Python:** an adapter refused for its observer wipes the copy of the secret it made, so none is left behind unwiped.
- **CI:** a re-run on main of a commit whose run already succeeded tests every language instead of diffing the commit
  against itself and testing nothing (CI and CodeQL).
- **All languages:** a `base_url` authority must be ASCII and must not hold `\` or `%`; an internationalized host is
  written in its IDNA ASCII form (`https://xn--exmple-cua.com`, not `https://exämple.com`). The host a profile judges is
  then always the host the request goes to. Before, the languages mapped a non-ASCII host differently: Java (IDNA2003)
  sent `straße.de` to `strasse.de` where the others go to `xn--strae-oqa.de`; a compatibility form of a URL delimiter
  (`https://user＠evil.com`, `https://evil.com：99999`) became userinfo or a port in Java and reached the network in Go;
  Go and Python accepted hosts with no IDNA form (`https://a＜b.com`); and Rust, TypeScript and Python accepted
  `https://evil.example\.api.example.com`, which their URL parsers send to `evil.example`, and `%41` escapes they decode
  into the host. The spec states the rule; TCK vectors `err-non-ascii-host`, `err-non-ascii-host-deviation-character`,
  `err-non-ascii-host-c1-control`, `err-backslash-in-authority`, `err-percent-escape-in-authority` and `err-fullwidth-*`
  pin it in every language, and `valid-idna-ascii-host-as-written` the accepted `xn--` form. A caller that wrote a
  Unicode host now writes its `xn--` form.
- **TypeScript, Python and Java:** an empty or whitespace-only `request.model` or tool name means every character has
  the Unicode `White_Space` property, as Rust and Go already tested it; the spec now says so. Java's `trim()` let a name
  of U+3000, U+00A0 or U+0085 reach the vendor, TypeScript's `trim()` sent a model of U+0085 and refused a tool name of
  U+FEFF, and Python and Java refused a tool name of U+001F. TCK wire cases
  `wire/preflight/err-blank-tool-name-ideographic-space`, `err-blank-tool-name-no-break-space`,
  `err-blank-model-next-line`, `tool-name-zero-width-no-break-space-not-blank` and `tool-name-unit-separator-not-blank`.
- **TypeScript, Python and Go:** a number in vendor JSON that no finite double can hold (`1e400`) fails with `parse`,
  and in `StreamAggregator` tool arguments with `invalid_tool_args`, as Rust and Java already did. TypeScript and Python
  read it as `Infinity` and Go kept its text, so it reached a tool input. An error body holding such a number is
  classified from its raw text, as one that is not JSON is; Python read its fields and could call it `context_exceeded`.
  The spec states the rule; TCK wire cases `wire/anthropic/err-unary-tool-input-number-overflows-double`,
  `wire/openai-chat/err-unary-tool-args-number-overflows-double`,
  `wire/openai-responses/err-unary-tool-args-number-overflows-double`,
  `wire/gemini/err-unary-function-args-number-overflows-double`,
  `wire/gemini/err-stream-function-args-number-overflows-double`, the three
  `err-400-body-number-overflows-double-classified-from-raw-text` cases (Anthropic, OpenAI Chat, Gemini) and vector
  `vectors/aggregator/err-invalid-tool-args-number-overflows-double`.
- **TypeScript and Java:** a vendor token count that is negative or fractional counts as unreported (`0`), as in Rust,
  Python and Go. Java passed a negative count through to `TokenUsage`, and TypeScript truncated `2.5` to `2`. The spec
  states the rule; TCK wire cases `wire/openai-chat/usage-counts-not-non-negative-integers-unreported` and
  `wire/gemini/usage-counts-not-non-negative-integers-unreported`.
- **All languages:** a `2xx` Chat Completions body that holds a top-level `error` object instead of a completion is an
  error, not a successful empty `end_turn` response. OpenRouter sends a `200 OK` with only an `error` when the upstream
  provider fails after the headers went out; `dispatch` now classifies it exactly as the same error in a stream chunk,
  with OpenRouter's error mapping applied to `error.code` first, so `502` with `provider_name` is `transient` and `402`
  is `configuration`. TypeScript's stream did not apply OpenRouter's mapping to an error chunk and now does. Rust also
  took a stream chunk whose `error` was `null` for a failure; only an `error` object is one now, as in the other
  languages. The spec states the rule; TCK wire cases `wire/openrouter/err-200-error-body-upstream-transient`,
  `err-200-error-body-402-configuration`, `wire/openai-chat/err-200-error-body-server-error-transient` and
  `streaming-null-error-field-not-an-error`.
- **All languages:** Gemini minted call ids are stripped on replay also when the tool name contains a colon
  (`ns:get_weather`, which Gemini allows). The check split the id at its first colons, took `get_weather:<uuid>` for the
  UUID, and sent the minted id to Gemini as `functionCall.id` and `functionResponse.id`; it now takes the UUID after the
  last colon. TCK wire case `wire/gemini/replay-strips-minted-ids-tool-name-with-colon`, which also pins stripping for a
  name without a colon; the loopback server's `body_absent_keys` now indexes arrays with numeric path segments.
- **TypeScript, Java and Go:** OpenRouter's `settled_cost_usd` is the same string in every language. A number
  `usage.cost` is written as the shortest decimal that reads back as the same double, in plain notation: TypeScript
  wrote `2e-7` for `0.0000002`, Java wrote `0.00000020`, and Go kept the wire's own text (`1.10e-7`). A number cost that
  is not a finite double (`1e400`) now fails with `parse` in every language: Rust and Java already refused it, Python
  returned `"Infinity"`, and TypeScript and Go dropped it. The spec now defines the string in place of "an exact decimal
  string"; TCK wire cases `wire/openrouter/settled-cost-plain-decimal-unary`, `-stream` and `err-cost-not-finite-parse`.
- **All languages:** `validate_dialect` walks the `properties` of every schema node, also one without `type`
  (`{"properties": {...}}` is valid JSON Schema). A disallowed keyword, an unsupported format or a `type: "object"` node
  without `additionalProperties: false` under such a node is now refused pre-flight as `configuration` instead of
  reaching the vendor, and its optional properties count toward `MAX_OPTIONAL_PARAMETERS`.
- **Rust:** the unit variants of the tagged enums (`ToolChoice`, `ResponseFormat`, `SafetyCategory`, `FinishReason`,
  `StreamingChunk::ToolUseStop`, `LlmProviderError::Cancelled`) refuse unknown keys, as their struct variants already
  did. A request with `tool_choice: {"kind": "auto", "name": "..."}` or `response_format: {"kind": "auto", "schema":
  ...}` is refused instead of being read as `auto` and sent without the tool or schema.
- **Go:** `ValidateDialect` and `IsStrictConformant` judge the JSON a schema marshals to. A schema whose `properties` or
  `$defs` are typed Go maps no longer skips the dialect gate or gets `strict: true` with optional properties, and a
  valid schema given as a struct, a typed map or `json.RawMessage` is no longer refused.
- **Go:** a `Message.Role` outside `system`, `user` and `assistant` (the zero value included) and a `Reasoning` outside
  the `ReasoningEffort` vocabulary are refused pre-flight as `configuration`. Chat Completions no longer drops such a
  message, the other adapters no longer send it as `user`, and Anthropic and Gemini no longer drop an unknown effort.
- **All languages:** a NaN or infinite `sampling.temperature` or `sampling.top_p` is refused pre-flight as
  `configuration`. JSON cannot carry such a value: Rust and TypeScript sent it as `null`, Go failed when the request was
  sent, and Python raised a `ValueError` from the HTTP encoder.
- **TypeScript, Python, Java:** `validate_dialect` walks `properties` and root `$defs` entries in code-point order of
  their names, as Rust and Go already did, so a schema with more than one violation reports the same first one in every
  language. Python and Java walked insertion order; TypeScript sorted by UTF-16 code unit.
- **Java:** `Sampling` refuses a non-finite `temperature` or `topP` and a negative `topK` with `LlmProviderException`
  (`configuration`) when it is built. Before, `dispatch`, `dispatchStream` and the cassette digest threw
  `IllegalArgumentException` for a NaN or infinite value.
- **Java:** following the documented module-path setup for `SecretStorage.SAFE_BUFFERS` no longer fails closed. The
  library's `requires static io.descoped.safe` never resolves the optional module, so the application must also
  `requires io.descoped.safe;` or pass `--add-modules io.descoped.safe`; `java/README.md`, `docs/guide/secrets.md` and
  the Javadoc now say so, the error names that remedy instead of saying the jar is missing, and a module-path test runs
  the documented setup.
- **Java:** `LlmProviderException.getMessage()` names the kind and the HTTP status for `Configuration` and `Status`
  errors too (`configuration error: ...`, `unexpected HTTP status 302: ...`). Their `message` component accessors
  overrode the rendering, so a refused redirect with an empty body had an empty exception message.
- **Java:** `ClientOptions` refuses a duration the egress cannot count in `long` nanoseconds (above about 292 years,
  such as `ChronoUnit.FOREVER.getDuration()` or Kotlin's `Duration.INFINITE`) with `configuration`. Such a value used to
  build and then throw `ArithmeticException` from `dispatch`, and from a stream only after the request was sent.
- **Java:** a host `java.net.URI` cannot parse as a server name (`my_host.example.com`, `a..b`, `-a.com`) is refused
  with `invalid_base_url`. Such a profile used to build, and every call then threw `IllegalArgumentException` from
  `java.net.http`.
- **TypeScript:** a timeout or retry wait above `2^31 - 1` ms no longer fires after 1 ms. Node.js clamps such a
  `setTimeout` to 1 ms, so a very long `streamIdleMs`, `unaryDeadlineMs` or `awaitingResponseMs` failed every call with
  `upstream_timeout`; timers are now armed at most `2^31 - 1` ms. TCK wire cases `unary-deadline-above-32-bit-ms` and
  `stream-timeouts-above-32-bit-ms` pin it in every language.
- **All languages:** one SSE event's data is now bounded. `data:` lines that never reach a blank line used to grow one
  event without limit (no chunk reached the caller and `stream_idle` never fired, since bytes kept arriving); the parser
  now fails with `parse` as soon as an event's data passes `MAX_SSE_EVENT_BYTES` (33,554,432 bytes, the unary body cap,
  so a stream accepts every response `dispatch` accepts). `SseParseError` gains the variant `event_too_large` (Go:
  `ErrSSEEventTooLarge`).
- **All languages:** an OpenAI Responses stream that the content filter cuts in the middle of a tool call now ends like
  `dispatch` of the same reply: the text with `filtered { safety }`. It failed with `parse` ("unterminated tool_use
  block"), because the stream had already sent the cut call's start and only `max_tokens` let the aggregator drop it.
  `StreamAggregator` now discards a tool call still open at `finalize` under `filtered` as it does under `max_tokens`
  and `stop_sequence`, since a filter cut is a truncation too (TCK vector
  `vectors/aggregator/truncated-tool-use-dropped-on-filtered`). The `openai` stream sends `tool_use_start` and the
  argument deltas as they arrive, as Anthropic and Gemini do, and sends `tool_use_stop` at the item's
  `response.output_item.done` only when its status is not `incomplete` and its arguments are empty or a JSON object by
  the strict loader; otherwise the call stays open for the aggregator to discard or refuse. `ttft_ms` of a reply that is
  only a tool call therefore measures the first tool chunk, not the whole call (TCK wire case
  `wire/openai-responses/stream-tool-call-chunks-arrive-live`). The spec now states the incomplete-reason mapping
  (`content_filter` is `filtered { safety }`) that the code and docs already followed.
- **All languages:** an OpenAI Responses `dispatch` gives the same `LlmResponse` or error as the stream of the same
  reply when a `function_call` is cut off (its status is `incomplete`, or its arguments are not empty or a JSON object).
  A `completed` response carrying such a call now fails with `parse`, as the stream fails with `unterminated_tool_use`;
  Rust, TypeScript, Python, Java and Go dropped it when only the item was incomplete. A `failed` response or a refusal
  with a cut-off call now drops the call and keeps the text, as the stream does; `dispatch` failed with `parse`. A
  `function_call` after a cut-off call now fails with `parse`, as the stream fails with `overlapping_tool_use_start`;
  `dispatch` returned the later call. TypeScript, Python, Java and Go also read a `failed` status as `filtered { other:
  "response.failed" }` in `dispatch` and on any terminal stream event, as Rust did, and Python no longer drops a call
  with empty arguments from an incomplete reply. The spec states the rules; TCK wire cases
  `wire/openai-responses/err-unary-completed-with-incomplete-tool-item`, `unary-failed-drops-truncated-args-tool`,
  `err-unary-tool-item-after-cut-off-call` and their `streaming` twins.
- **TypeScript, Python, Java and Go:** a Chat Completions `dispatch` whose reply carries tool calls with `finish_reason:
  "content_filter"` (or any reason other than `stop`, `length` and `tool_calls`) now reports `filtered` as the stream of
  the same reply does, instead of `tool_use`, which hid the vendor's content-filter flag from a caller about to run the
  tool. Only `end_turn` becomes `tool_use`, as in the aggregator and in Rust.
- **Python, Java and Go:** a mid-stream OpenAI Responses `error` event with no code whose message names the context
  length (for example "maximum context length") now fails with `context_exceeded`, as the same text in a `400` body
  does. Python checked only the code and type there, and Java and Go read the event's own `type: "error"` as an error
  type, which turned off the message check. Go and Python now apply one overflow predicate to error bodies and stream
  events alike.
- **All languages:** an OpenAI Responses stream drops a `function_call` whose arguments were cut short on an incomplete
  reply even when its item carries no `incomplete` status, as `dispatch` does; it failed with `parse`. A call whose
  arguments are not a whole JSON object at its `output_item.done` stays open to the end of the stream, and on a
  completed reply it still fails closed. TypeScript no longer reads the done item's own `arguments` for this, only the
  streamed deltas, like the other languages.
- **Rust, TypeScript, Python and Java:** an empty `code` or `type` in an OpenAI error counts as absent, as in Go, so a
  `400` whose message names the context length is `context_exceeded`.
- **Python and Java:** a Responses stream `error` event without a `message` no longer matches the overflow phrases
  against the raw event JSON; like Rust, TypeScript and Go, they match a fixed text, so a phrase in another field no
  longer turns a `status` error into `context_exceeded`.
- **Rust:** a `dispatch`, `dispatch_stream` or `list_models` future that the caller drops (`tokio::time::timeout`,
  `select!`, a dropped server handler) now reports to the observer: the attempt in flight ends with an `AttemptEndEvent`
  without `http_status`, then one `CallEndEvent` with outcome `error` and `error_kind` `cancelled`. Both were lost, so
  metrics and span-per-call tracing missed exactly the timed-out and abandoned calls.
- **TypeScript:** `ReplayProvider.fromCassette` validates the cassette it loads, as the other four languages do. It
  queued every entry's response unchecked, so a cassette with an unknown key, a finish reason outside the closed union,
  a negative token count or an unknown capability replayed as a valid `LlmResponse`, and one without `entries` failed
  with a plain `TypeError`. Each now fails with `configuration`; the cassette replay TCK cases pin it.
- **Python and Java:** a negative token count in an `LlmResponse` or streaming `usage` read from JSON (a cassette entry,
  for one) is refused with `configuration`. The spec makes the counts non-negative integers, and Rust and Go already
  refused one. TCK case `vectors/cassette/err-negative-usage`.
- **TCK:** an observer attempt's `safe_headers` is compared exactly, not as a subset, in all five runners. A header
  outside the safe header allowlist that reached `on_attempt_end`, such as the `set-cookie` that
  `wire/openai-responses/unary-chat-no-reasoning-double-count` serves for this purpose, passed every runner. The spec
  states the rule and the scenario schema's description says the same.
- **Docs:** the Go guide's error switch printed `RetryAfterSeconds`, a `*uint64`, as a pointer address. It now prints
  the seconds, and no value when the final `429` had no `Retry-After`.
- **Releases:** the crates.io and npm publish workflows no longer run dependency code where a publish token can be
  minted or is held. `publish-rust.yml` packaged and built the crate (its dependencies' build scripts and proc-macros)
  in the job with the `crates-io` environment and `id-token: write`, also on a dry run, and the final `cargo publish`
  compiled again with the token in its environment; `publish-ts.yml` ran pnpm and `tsc` in the job with the `npm`
  environment. Each now builds in a job without the environment or `id-token`, as `publish-python.yml` already did, and
  publishes from a second job that runs only `cargo publish --no-verify` of the verified commit, or `npm publish` of the
  uploaded tarball. Both publish through OIDC trusted publishing alone: the fallbacks to a static `CRATES_IO_TOKEN` or
  `NPM_TOKEN` are gone.
- **Releases:** `publish-python.yml` uploads through PyPI trusted publishing, with PEP 740 attestations. It passed the
  static `PYPI_API_TOKEN`, which turned trusted publishing and attestations off, so the published files had no
  provenance; it now reads no PyPI token.
- **CI:** a push to `main` is tested from the head of the last successful run on `main`, not from the previous push. A
  newer push replaces a pending run in the concurrency group, and the next run diffed only its own push, so a cancelled
  run's languages went untested on `main` and its Java change was not published as a SNAPSHOT until a later push touched
  `java/`; a failed language was likewise skipped by the next run that did not touch it. CodeQL's push runs choose their
  languages the same way.
- **Rust and TypeScript:** a `base_url` whose first `://` comes after the host (`http:evil.example/://localhost`,
  `http:/evil.example/://localhost`, `http:\\evil.example/://localhost`) is refused as `invalid_base_url`. It used to be
  judged loopback from the text after that `://` while the URL parser sent the request to the host before it, so the key
  went over plain `http://` to that host. An empty authority (`https:///api.example.com`) is refused too. The spec now
  says the scheme is followed directly by `//` and a non-empty authority; four profile vectors pin it in every language.
- **Python:** `ProviderProfile`'s constructor and `dataclasses.replace` run the same validation as
  `ProviderProfile.create`, so a profile with a non-loopback `http://` base URL, or a remote one marked keyless, can no
  longer be built that way. `allows_authless` is computed, not passed.
- **Rust, TypeScript, Python, Java and Go:** a plain `http://` request, which only a loopback `base_url` allows, is sent
  direct and never through a proxy (`HTTP_PROXY`, `ALL_PROXY`, Node's `NODE_USE_ENV_PROXY`, or a Java default
  `ProxySelector`), so the key and prompt no longer reach a proxy host in clear text. `https://` requests keep each
  stack's proxy handling. The spec states the rule, and each language pins it with a test.
- **Go:** formatting a provider with `%s` or `%q` no longer prints its API key or token as decimal bytes. This happened
  for a provider built with `ClientOptions.Observer`, a `RecordingProvider`, and a caller's struct holding a provider or
  a `*ProviderCredential` in an unexported field: `fmt` reached the adapter by reflection and, for those verbs, dumped
  its fields. Every secret byte slice (in `ProviderCredential` and the four adapters) now sits behind a pointer, which
  `fmt` prints only as an address. `TestProviderRedactionCanary` formats each of these holders with every verb and looks
  for the secret as text, decimal and hex bytes.
- **Python:** a credential with a lone surrogate (what `os.environ` gives for a byte that is not UTF-8) is refused as
  `configuration`, as the spec requires. It raised a builtin `UnicodeEncodeError` whose `.object` held the whole secret.
- **TypeScript:** a concrete adapter that refuses `ClientOptions.observer` no longer leaves an unwiped copy of the
  secret behind. Each adapter builds its egress, which holds the refusal, before it copies the credential.

### Removed

- **Rust (breaking, needs a minor version bump):** `HttpEgress::new` is removed. It took no `base_url`, so the client it
  built still sent a plain `http://` request through an environment proxy.
- **Rust (breaking, needs a minor version bump):** the `egress` module is crate-private, so
  `descoped_llm_client::egress::*` paths no longer resolve. `HttpEgress` could no longer be built outside the crate.
  `capture_safe_headers`, `exponential_backoff`, `parse_retry_after`, `MAX_RESPONSE_BODY_BYTES` and
  `MAX_ERROR_BODY_BYTES` are public at the crate root; validate options with `ClientOptions::validate`.

[spec-0.2.0-attempt-loop]: https://github.com/descoped/llm-client/blob/v0.2.0/spec/v0.1.md#621-the-attempt-loop
[spec-0.2.0-sampling-rules]: https://github.com/descoped/llm-client/blob/v0.2.0/spec/v0.1.md#common-request-and-sampling-rules
[spec-0.2.0-request-types]: https://github.com/descoped/llm-client/blob/v0.2.0/spec/v0.1.md#24-conversation-request-and-response-types

## 0.1.1 - 2026-12-17

Published: Python, Go

A patch release of the Go and Python clients. Rust, TypeScript and Java have no change in this release, so they stay at
0.1.0 on their registries; from this version on, a release publishes only the packages it changes.

### Fixed

- **Go:** cancelling a stream now stops it at once. `ChunkStream.Next` and `All` check the caller's context before every
  chunk, so no chunk already buffered (up to 32) and no other error is delivered after a cancel, as in the other
  languages.
- **Go:** a slow consumer no longer gets a spurious `upstream_timeout { phase: "stream_idle" }`. The idle timer is reset
  after a read's chunks are handed over, so only silence on the wire counts.
- **Go and Python:** `RecordingProvider` and `ReplayProvider` keep their own copy of each response. A caller's change to
  a response it was given (a tool input, a signature) no longer changes a recording, a cassette or a later replay, as
  `docs/guide/cassettes.md` promises and Rust, TypeScript and Java already did.

### Added

- **Releases:** a release publishes only the packages it changes. The five packages keep one version number and one tag,
  and every package is bumped to it, so a package nothing changed in skips that version on its registry. The
  `Published:` line under each version's heading says which packages it published (`RELEASING.md`).
- **TCK:** `pause_after_first_chunk_ms` (the runner stops pulling a stream for that long after the first chunk) and
  `expected.max_chunks`, with the wire cases `stream-slow-consumer-not-idle` and
  `err-cancel-mid-stream-no-stale-chunks`. The spec now states both rules in words: no chunk after a cancel, and time
  the caller takes is not wire silence.

## 0.1.0 - 2026-12-16

Published: Rust, TypeScript, Python, Java, Go

Initial public release of `descoped/llm-client`: a direct, zero-framework LLM wire client across five native implementations bound by one shared specification (`spec/v0.1.md`) and one executable conformance suite (`tck/`).

### Packages

- **Rust:** `descoped-llm-client` (`descoped_llm_client`, edition 2024, MSRV 1.100)
- **TypeScript:** `@descoped/llm-client` (strict ESM, Node >= 24, zero runtime dependencies)
- **Python:** `descoped-llm-client` (`import descoped_llm_client`, Python >= 3.11, `asyncio`, `httpx` only)
- **Java:** `io.descoped.llm:llm-client` (Java 25+, JPMS `io.descoped.llm.client`, Kotlin JVM 25+ compatible via
  optional JSpecify `@NullMarked` / `@Nullable`, optional `io.descoped.safe:safe-buffers` off-heap secret storage)
- **Go:** `github.com/descoped/llm-client/go` (Go 1.26+, stdlib-only, zero external dependencies)

### Highlights

- **Five vendor adapters, one credential per platform:** OpenAI (Responses API, also accepting Responses-compatible
  endpoints), OpenAI-compatible (Chat Completions, Azure OpenAI, and keyless local loopback endpoints), Google Gemini
  (Developer API and Vertex AI via `gcp_adc`), Anthropic (Messages API with adaptive reasoning and ephemeral prompt
  caching), and OpenRouter.
- **Secret isolation and fail-closed validation:** `ProviderProfile` is secret-free by construction;
  `ProviderCredential` redacts to `<redacted:kind>` in every string, debug, repr, log, and error path; every concrete
  provider owns its own copy of the secret bytes, wipes them on close/drop, and fails closed afterwards. Unknown keys,
  incompatible credentials, malformed keys, unadvertised capabilities, non-loopback `http://` URLs, redirects, and
  ambiguous model routes are refused before any network call.
- **Ergonomic, thin facade:** Seven direct vendor factories (`openai`, `gemini`, `gemini_vertex`, `anthropic`,
  `openrouter`, `openai_compatible`, `azure_openai`), `LlmResponse` projections (`text`, `thinking`, `tool_uses`,
  verbatim `to_assistant_message` preserving opaque reasoning/tool signatures, strict `parse_json`), `Message`
  tool-result constructors, `collect_stream` / `ChunkStream.collect`, live paginated `list_models()`, and
  `reconcile_catalog`.
- **Production egress, streaming, observability, and testing:** Bounded WHATWG-subset SSE parser and normative
  `StreamAggregator` matching unary responses identically; configurable connect, unary, header, and raw-byte stream-idle
  timeouts; bounded `429`-only retries honouring `Retry-After` and cancellable while sleeping; closed, secret-free
  `ClientOptions.observer` telemetry (`AttemptEndEvent` + `CallEndEvent` with `TokenUsage`); structured-output JSON
  Schema dialect validation and explicit tool coercion; and cross-language RFC 8785 JCS cassette recording/replay
  (`RecordingProvider` / `ReplayProvider`).
