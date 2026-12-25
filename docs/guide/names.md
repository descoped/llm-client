---
title: Names across languages
description: >-
  Canonical llm-client type, factory, method, option, and error names across Rust, TypeScript, Python, Java, Kotlin,
  and Go.
order: 24
section: Languages
---

# Names across languages

Five implementations expose the same contract to six languages. Kotlin uses the Java API directly, with JSpecify
nullability annotations and exhaustive `when` over sealed interfaces. In Java and Kotlin, core types live in
`io.descoped.llm.client`; subpackage names appear in each section where they differ.

## Packages and modules

| Concept | Rust | TypeScript | Python | Java / Kotlin | Go |
| --- | --- | --- | --- | --- | --- |
| Package or module | `descoped-llm-client` | `@descoped/llm-client` | `descoped-llm-client` | `io.descoped.llm:llm-client` | `github.com/descoped/llm-client/go` |
| Import name | `descoped_llm_client` | `@descoped/llm-client` | `descoped_llm_client` | `io.descoped.llm.client` | `llmclient` |

## Provider factories and construction

Rust pairs each direct factory with a `*_with` variant for custom base URLs or `ClientOptions`. TypeScript accepts an
optional options object, and Python uses keyword arguments. Java overloads static methods on `LlmProviders` (including
`char[]` overloads), and Go accepts variadic `DirectOption` functions.

| Concept | Rust | TypeScript | Python | Java / Kotlin | Go |
| --- | --- | --- | --- | --- | --- |
| Create from profile | `create_provider` | `createProvider` | `create_provider` | `LlmProviders.create` | `CreateProvider` |
| OpenAI (Responses) | `openai`, `openai_with` | `openai` | `openai` | `LlmProviders.openai` | `OpenAI` |
| Gemini (Developer) | `gemini`, `gemini_with` | `gemini` | `gemini` | `LlmProviders.gemini` | `Gemini` |
| Gemini (Vertex AI) | `gemini_vertex`, `gemini_vertex_with` | `geminiVertex` | `gemini_vertex` | `LlmProviders.geminiVertex` | `GeminiVertex` |
| Anthropic | `anthropic`, `anthropic_with` | `anthropic` | `anthropic` | `LlmProviders.anthropic` | `Anthropic` |
| OpenRouter | `openrouter`, `openrouter_with` | `openrouter` | `openrouter` | `LlmProviders.openrouter` | `OpenRouter` |
| OpenAI-compatible | `openai_compatible`, `openai_compatible_with` | `openaiCompatible` | `openai_compatible` | `LlmProviders.openaiCompatible` | `OpenAICompatible` |
| Azure OpenAI | `azure_openai`, `azure_openai_with` | `azureOpenai` | `azure_openai` | `LlmProviders.azureOpenai` | `AzureOpenAI` |
| System One decisions | `system_one`, `system_one_with` | `systemOne` | `system_one` | `LlmProviders.systemOne` | `SystemOne` |
| Direct factory options | `*_with` parameters | `DirectFactoryOptions` | `base_url`, `options` kwargs | Method overloads | `DirectOption`, `WithBaseURL`, `WithClientOptions` |

## Profiles, credentials and auth mode

In Python, `ProviderCredential` is a type alias for the three credential classes. Java adds `SecretStorage` (`HEAP`
default, `SAFE_BUFFERS` opt-in) to select the storage backend for secret bytes.

| Concept | Rust | TypeScript | Python | Java / Kotlin | Go |
| --- | --- | --- | --- | --- | --- |
| Wire protocol enum | `ProviderKind` | `ProviderKind` | `ProviderKind` | `ProviderKind` | `ProviderKind` |
| Catalog key of a kind | `kind.catalog_provider()` | `catalogProviderForKind(kind)` | `kind.catalog_provider()` | `kind.catalogProvider()` | `kind.CatalogProvider()` |
| Profile params | `ProviderProfileParams` | `ProviderProfileParams` | `ProviderProfileParams` | `ProviderProfileParams` | `ProviderProfileParams` |
| Validated profile | `ProviderProfile` | `ProviderProfile` | `ProviderProfile` | `ProviderProfile` | `ProviderProfile` |
| Build profile | `ProviderProfile::new` | `ProviderProfile.create` | `ProviderProfile.create` | `ProviderProfile.of` | `NewProviderProfile` |
| Normalized profile as JSON | `serde_json::to_value` | `toJSON()` (`NormalizedProviderProfileJson`) | `to_dict()` | `toJson()` | `json.Marshal` |
| Parse profile JSON | `ProviderProfile::from_json_value` | `ProviderProfile.fromJson` | `ProviderProfile.from_dict` | `ProviderProfile.fromJson`, `fromMap` | `ParseProviderProfileJSON` |
| Credential container | `ProviderCredential` | `ProviderCredential` (`kind`: `ProviderCredentialKind`) | `ProviderCredential` | `ProviderCredential` | `ProviderCredential` |
| API key credential | `ProviderCredential::api_key` | `ProviderCredential.apiKey` | `ApiKeyCredential` | `ProviderCredential.apiKey` | `NewAPIKeyCredential` |
| OAuth bearer credential | `ProviderCredential::oauth_bearer` | `ProviderCredential.oauthBearer` | `OauthBearerCredential` | `ProviderCredential.oauthBearer` | `NewOAuthBearerCredential` |
| GCP ADC credential | `ProviderCredential::gcp_adc` | `ProviderCredential.gcpAdc` | `GcpAdcCredential` | `ProviderCredential.gcpAdc` | `NewGCPADCCredential` |
| GCP ADC project and location | `gcp_project()`, `gcp_location()` (`Option`) | `gcpProject`, `gcpLocation` | `project`, `location` | `project()`, `location()` | `GCPProject()`, `GCPLocation()` (and a `bool`) |
| Credential closed state | None (closed on `Drop`) | `isClosed` | `is_closed` | `isClosed()` | `IsClosed()` |
| Auth mode projection | `ProviderAuthMode` | `ProviderAuthMode` | `ProviderAuthMode` | `ProviderAuthMode` | `ProviderAuthMode` |
| Auth mode of a credential | `credential.auth_mode()` | `credential.authMode()` | `credential_auth_mode(credential)` | `credential.authMode()` | `credential.AuthMode()` |
| Secret storage backend | `Drop` zeroization | `Uint8Array` zeroed on `close` | `bytearray` zeroed on `close` | `SecretStorage` (`HEAP`, `SAFE_BUFFERS`) | `[]byte` cleared on `Close` |

## Closed vocabularies by name

Every value of a closed vocabulary has one wire name, identical in configuration, in JSON and in every language. The
table shows `ReasoningEffort`. In Rust, Python, Java and Go, every vocabulary with caller-settable values, such as
`ProviderKind` and `ImageFormat`, has the same functions. In TypeScript, each of these vocabularies is a string union
with an `ALL_` list.

| Concept | Rust | TypeScript | Python | Java / Kotlin | Go |
| --- | --- | --- | --- | --- | --- |
| Parse a wire name | `"high".parse::<ReasoningEffort>()` | `parseReasoningEffort("high")` | `ReasoningEffort("high")` | `ReasoningEffort.fromWireValue("high")` | `ReasoningEffort("high")`, then `IsValid()` |
| Wire name of a value | `effort.as_str()` | The value itself | `effort.value` | `effort.wireValue()` | `string(effort)` |
| All values | `ReasoningEffort::ALL` | `ALL_REASONING_EFFORTS` | `list(ReasoningEffort)` | `ReasoningEffort.values()` | `AllReasoningEfforts()` |

## Core call interface

Rust releases HTTP pools and zeroizes secrets automatically on `Drop`. TypeScript, Python, Java, and Go expose explicit
closing methods and scoped resource syntax.

| Concept | Rust | TypeScript | Python | Java / Kotlin | Go |
| --- | --- | --- | --- | --- | --- |
| Provider interface | `Provider` | `Provider` | `Provider` | `Provider` | `Provider` |
| Profile identifier | `name()` | `name()` | `name()` | `name()` | `Name()` |
| Wire protocol kind | `kind()` | `kind()` | `kind()` | `kind()` | `Kind()` |
| Auth mode | `auth_mode()` | `authMode()` | `auth_mode()` | `authMode()` | `AuthMode()` |
| Chat accessor | `chat()` (`Option`) | `chat` (optional property) | `chat()` (or `None`) | `chat()` (`Optional`) | `Chat()` (and a `bool`) |
| Embedder accessor | `embedder()` (`Option`) | `embedder` (optional property) | `embedder()` (or `None`) | `embedder()` (`Optional`) | `Embedder()` (and a `bool`) |
| Transcriber accessor | `transcriber()` (`Option`) | `transcriber` (optional property) | `transcriber()` (or `None`) | `transcriber()` (`Optional`) | `Transcriber()` (and a `bool`) |
| Image generator accessor | `image_generator()` (`Option`) | `imageGenerator` (optional property) | `image_generator()` (or `None`) | `imageGenerator()` (`Optional`) | `ImageGenerator()` (and a `bool`) |
| Speech generator accessor | `speech_generator()` (`Option`) | `speechGenerator` (optional property) | `speech_generator()` (or `None`) | `speechGenerator()` (`Optional`) | `SpeechGenerator()` (and a `bool`) |
| Decider accessor | `decider()` (`Option`) | `decider` (optional property) | `decider()` (or `None`) | `decider()` (`Optional`) | `Decider()` (and a `bool`) |
| No call interfaces (custom provider) | trait defaults | properties omitted | method defaults | interface defaults | embed `NoCalls` |
| List models | `list_models` | `listModels` | `list_models` | `listModels` | `ListModels` |
| Page limit of a model list | `MAX_MODEL_LIST_PAGES` | `MAX_MODEL_LIST_PAGES` | `MAX_MODEL_LIST_PAGES` | `Provider.MAX_MODEL_LIST_PAGES` | `MaxModelListPages` |
| Chat interface | `Chat` | `Chat` | `Chat` | `Chat` | `Chat` |
| Chat capability enum | `ChatCapability` | `ChatCapability` | `ChatCapability` | `ChatCapability` | `ChatCapability` |
| Chat capabilities | `capabilities()` | `capabilities()` | `capabilities()` | `capabilities()` | `Capabilities()` |
| Multiple opening system messages capability | `ChatCapability::MultipleOpeningSystemMessages` | `"multiple_opening_system_messages"` | `ChatCapability.MULTIPLE_OPENING_SYSTEM_MESSAGES` | `ChatCapability.MULTIPLE_OPENING_SYSTEM_MESSAGES` | `CapabilityMultipleOpeningSystemMessages` |
| Later system message capability | `ChatCapability::LaterSystemMessage` | `"later_system_message"` | `ChatCapability.LATER_SYSTEM_MESSAGE` | `ChatCapability.LATER_SYSTEM_MESSAGE` | `CapabilityLaterSystemMessage` |
| Set of chat capabilities | `BTreeSet<ChatCapability>` | `ReadonlySet<ChatCapability>` | `frozenset[ChatCapability]` | `Set<ChatCapability>` | `ChatCapabilitySet` |
| Minimum output tokens | `min_output_tokens()` | `minOutputTokens()` | `min_output_tokens()` | `minOutputTokens()` | `MinOutputTokens()` |
| Unary call | `dispatch` | `dispatch` | `dispatch` | `dispatch` | `Dispatch` |
| Streaming call | `dispatch_stream` | `dispatchStream` | `dispatch_stream` | `dispatchStream` | `DispatchStream` |
| Preflight validation | `preflight_check` | `preflightCheck` | `preflight_check` | `Preflight.check` | `PreflightCheck` |
| Close or dispose | `Drop` | `close()`, `[Symbol.dispose]()` | `aclose()`, `async with` | `close()` (`AutoCloseable`) | `Close()` (`io.Closer`) |
| Cancellation primitive | `CancellationToken` | `AbortSignal` | `CancellationToken` | `CancellationToken` | `context.Context` |

## Requests and messages

| Concept | Rust | TypeScript | Python | Java / Kotlin | Go |
| --- | --- | --- | --- | --- | --- |
| Completion request | `LlmRequest` | `LlmRequest` | `LlmRequest` | `LlmRequest` | `LlmRequest` |
| Request constructor | `LlmRequest::new` + `with_*` | `createRequest(LlmRequestInput)` | `LlmRequest(...)` | `LlmRequest.builder` | `LlmRequest{...}` |
| Provider options | `with_provider_options(Map<String, Value>)` | `provider_options` (`JsonObject`) | `provider_options` (`Mapping`) | `providerOptions(JsonObject)`, `withProviderOptions(JsonObject)` | `ProviderOptions` (`map[string]any`) |
| Message | `Message` | `Message` | `Message` | `Message` | `Message` |
| Role enum | `Role` | `Role` | `Role` | `Role` | `Role` |
| System message helper | `Message::system` | `systemMessage` | `Message.system` | `Message.system` | `SystemMessage` |
| User message helper | `Message::user` | `userMessage` | `Message.user` | `Message.user` | `UserMessage` |
| Assistant message helper | `Message::assistant` | `assistantMessage` | `Message.assistant` | `Message.assistant` | `AssistantMessage` |
| Tool result message | `Message::tool_result` | `toolResultMessage` | `Message.tool_result` | `Message.toolResult` | `ToolResultMessage` |
| Tool error message | `Message::tool_error` | `toolErrorMessage` | `Message.tool_error` | `Message.toolError` | `ToolErrorMessage` |
| Parallel tool results | `Message::tool_results` | `toolResultsMessage` | `Message.tool_results` | `Message.toolResults` | `ToolResultsMessage` |
| Content block union | `ContentBlock` | `ContentBlock` | `ContentBlock` | `ContentBlock` | `ContentBlock` |
| Text block | `ContentBlock::text` | `textBlock` | `TextBlock` | `ContentBlock.text` | `TextBlock` |
| Image block | `ContentBlock::image` | `imageBlock` | `ImageBlock` | `ContentBlock.image` | `ImageBlock` |
| Document block | `ContentBlock::document`, `ContentBlock::document_with_filename` | `documentBlock` | `DocumentBlock` | `ContentBlock.document` | `DocumentBlock` |
| Image or document block | `ContentBlock::Image`, `ContentBlock::Document` | `MediaBlock` | `ImageBlock`, `DocumentBlock` | `ContentBlock.Media` | `MediaBlock` |
| Tool result with media | `ContentBlock::tool_result_with_media` | `toolResultBlock(..., media)` | `ToolResultBlock(..., media=...)` | `ContentBlock.toolResult(..., media)` | `ToolResultBlock{..., Media: ...}` |
| Tool result with provider data | `ContentBlock::tool_result_with_data` | `toolResultBlock(..., media, data)` | `ToolResultBlock(..., data=...)` | `ContentBlock.toolResult(..., media, data)` | `ToolResultBlock{..., Data: ...}` |
| Media source union | `MediaSource` | `MediaSource` | `MediaSource` | `MediaSource` | `MediaSource` |
| Base64 media source | `MediaSource::base64` | `{ kind: "base64", ... }` | `Base64Source` | `MediaSource.base64` | `Base64Source` |
| URL media source | `MediaSource::url` | `{ kind: "url", ... }` | `UrlSource` | `MediaSource.url` | `URLSource` |
| Tool definition | `ToolDefinition` | `ToolDefinition` | `ToolDefinition` | `ToolDefinition` | `ToolDefinition` |
| Provider tool union | `ProviderTool` | `ProviderTool` | `ProviderTool` | `ProviderTool` | `ProviderTool` |
| Provider web search | `ProviderTool::web_search`, `WebSearch` | `{ kind: "web_search", ... }` | `WebSearch` | `ProviderTool.webSearch`, `ProviderTool.WebSearch` | `WebSearchTool` |
| Provider web fetch | `ProviderTool::web_fetch`, `WebFetch` | `{ kind: "web_fetch", ... }` | `WebFetch` | `ProviderTool.webFetch`, `ProviderTool.WebFetch` | `WebFetchTool` |
| Provider code execution | `ProviderTool::code_execution`, `CodeExecution` | `{ kind: "code_execution", ... }` | `CodeExecution` | `ProviderTool.codeExecution`, `ProviderTool.CodeExecution` | `CodeExecutionTool` |
| Provider file search | `ProviderTool::file_search`, `FileSearch`, `FileFilter` | `{ kind: "file_search", ... }` | `FileSearch` | `ProviderTool.fileSearch`, `ProviderTool.FileSearch` | `FileSearchTool`, `FileFilter` (`FileFilterObject`, `FileFilterExpression`) |
| Provider MCP servers | `ProviderTool::mcp`, `Mcp`, `McpServer` | `{ kind: "mcp", servers }`, `McpServer` | `Mcp`, `McpServer` | `ProviderTool.mcp`, `ProviderTool.Mcp`, `McpServer` | `MCPTool`, `MCPServer` |
| Provider tool search | `ProviderTool::tool_search`, `ToolSearch` | `{ kind: "tool_search" }` | `ToolSearch` | `ProviderTool.toolSearch`, `ProviderTool.ToolSearch` | `ToolSearchTool` |
| Deferred tool or server | `defer_loading` | `defer_loading` | `defer_loading` | `withDeferLoading`, `deferLoading()` | `DeferLoading` |
| Search user location | `UserLocation` | `UserLocation` | `UserLocation` | `UserLocation` | `UserLocation` |
| Search time range | `TimeRange` | `TimeRange` | `TimeRange` | `TimeRange` | `TimeRange` |
| Computer use | `ComputerUse`, `with_computer_use` | `ComputerUse` (`computer_use: { ... }`) | `ComputerUse` | `ComputerUse`, `computerUse(...)` | `ComputerUse` |
| Computer environment | `ComputerEnvironment` | `ComputerEnvironment` | `ComputerEnvironment` | `ComputerEnvironment` | `ComputerEnvironment` |
| Provider tool block | `ContentBlock::ProviderTool` | `{ kind: "provider_tool", ... }` | `ProviderToolBlock` | `ContentBlock.ProviderTool` | `ProviderToolBlock` |
| Text citation | `Citation` | `Citation` | `Citation` | `Citation` | `Citation` |
| Tool choice union | `ToolChoice` | `ToolChoice` | `ToolChoice` | `ToolChoice` | `ToolChoice` |
| Response format union | `ResponseFormat` | `ResponseFormat` | `ResponseFormat` | `ResponseFormat` | `ResponseFormat` |
| Sampling parameters | `Sampling` | `Sampling` | `Sampling` | `Sampling` | `Sampling` |
| Reasoning effort | `ReasoningEffort` | `ReasoningEffort` | `ReasoningEffort` | `ReasoningEffort` | `ReasoningEffort` |
| Reasoning field (profile) | `ReasoningField` | `ReasoningField` | `ReasoningField` | `ReasoningField` | `ReasoningField` |

## Responses and projections

TypeScript exposes response projections as free functions over plain `LlmResponse` objects. Python defines `text`,
`thinking`, and `tool_uses` as properties. Go decodes response JSON into a caller-supplied destination pointer via
`DecodeJSON`.

| Concept | Rust | TypeScript | Python | Java / Kotlin | Go |
| --- | --- | --- | --- | --- | --- |
| Completion response | `LlmResponse` | `LlmResponse` | `LlmResponse` | `LlmResponse` | `LlmResponse` |
| Concatenated text | `resp.text()` | `responseText(resp)` | `resp.text` | `resp.text()` | `resp.Text()` |
| Concatenated thinking | `resp.thinking()` | `responseThinking(resp)` | `resp.thinking` | `resp.thinking()` | `resp.Thinking()` |
| Code execution container ID | `resp.container_id()` | `responseContainerId(resp)` | `resp.container_id` | `resp.containerId()` | `resp.ContainerID()` |
| Tool-use blocks | `resp.tool_uses()` (`Vec<ToolUseRef>`) | `responseToolUses(resp)` | `resp.tool_uses` | `resp.toolUses()` | `resp.ToolUses()` |
| Assistant replay message | `resp.to_assistant_message()` | `toAssistantMessage(resp)` | `resp.to_assistant_message()` | `resp.toAssistantMessage()` | `resp.ToAssistantMessage()` |
| Strict JSON parse | `resp.parse_json()` | `responseParseJson(resp)` | `resp.parse_json()` | `resp.parseJson()` | `resp.DecodeJSON(&dst)` |
| Finish reason | `FinishReason` | `FinishReason` | `FinishReason` | `FinishReason` | `FinishReason` |
| Malformed output | `FinishReason::MalformedOutput` | `{ kind: "malformed_output" }` | `FinishReasonMalformedOutput` | `FinishReason.MalformedOutput` | `FinishReasonMalformedOutput` |
| Safety category | `SafetyCategory` | `SafetyCategory` | `SafetyCategory` | `SafetyCategory` | `SafetyCategory` |
| Token usage | `Option<TokenUsage>` | `TokenUsage` | `TokenUsage` | `TokenUsage` | `*TokenUsage` |
| Service tier | `resp.service_tier` (`Option<String>`) | `resp.service_tier` | `resp.service_tier` | `resp.serviceTier()` | `resp.ServiceTier` (`*string`) |
| Upstream route metadata | `UpstreamRoute` | `UpstreamRoute` | `UpstreamRoute` | `UpstreamRoute` | `UpstreamRoute` |

## Streaming

Java streaming types live in `io.descoped.llm.client.streaming`. Java renames `StreamAggregator.finalize` to
`finalizeResponse` and places `collect` directly on `ChunkStream`. Go capitalizes `SSE` in `SSEParser` and `SSEEvent`.

| Concept | Rust | TypeScript | Python | Java / Kotlin | Go |
| --- | --- | --- | --- | --- | --- |
| Chunk stream | `ChunkStream` | `ChunkStream` | `ChunkStream` | `ChunkStream` | `*ChunkStream` |
| Custom chunk stream | `Box::pin` of any `Stream` | Any `AsyncIterable`, such as an `async function*` | Any `AsyncIterator`, such as an async generator | A class that implements `ChunkStream` | `NewChunkStream(ctx, chunks)` |
| Streaming chunk union | `StreamingChunk` | `StreamingChunk` | `StreamingChunk` | `StreamingChunk` | `StreamingChunk` |
| Stream aggregator | `StreamAggregator` | `StreamAggregator` | `StreamAggregator` | `StreamAggregator` | `StreamAggregator` |
| Feed one chunk | `agg.push(chunk)` | `agg.push(chunk)` | `agg.push(chunk)` | `agg.push(chunk)` | `agg.Push(chunk)` |
| Finalize response | `agg.finalize()` | `agg.finalize()` | `agg.finalize()` | `agg.finalizeResponse()` | `agg.Finalize()` |
| Drain and aggregate | `collect_stream` | `collectStream` | `collect_stream` | `stream.collect` | `CollectStream` |
| SSE parser | `SseParser` | `SseParser` | `SseParser` | `SseParser` | `SSEParser` (`NewSSEParser`) |
| Feed SSE bytes | `push_bytes` | `pushBytes` | `push_bytes` | `pushBytes` | `PushBytes` |
| Flush SSE at EOF | `finish` | `finish` | `finish` | `finish` | `Finish` |
| SSE event frame | `SseEvent` | `SseEvent` | `SseEvent` | `SseEvent` | `SSEEvent` |
| Max SSE line constant | `MAX_SSE_LINE_BYTES` | `MAX_SSE_LINE_BYTES` | `MAX_SSE_LINE_BYTES` | `SseParser.MAX_SSE_LINE_BYTES` | `MaxSSELineBytes` |
| Max SSE event constant | `MAX_SSE_EVENT_BYTES` | `MAX_SSE_EVENT_BYTES` | `MAX_SSE_EVENT_BYTES` | `SseParser.MAX_SSE_EVENT_BYTES` | `MaxSSEEventBytes` |

## Routing and catalogs

Java's `ModelRouter`, `ResolvedModelRoute` and `CatalogReconciliation` live in `io.descoped.llm.client.routing`;
`ModelSpec` and `ModelInfo` are in `io.descoped.llm.client`.

| Concept | Rust | TypeScript | Python | Java / Kotlin | Go |
| --- | --- | --- | --- | --- | --- |
| Catalog model spec | `ModelSpec` | `ModelSpec` | `ModelSpec` | `ModelSpec` | `ModelSpec` |
| Listed model metadata | `ModelInfo` | `ModelInfo` | `ModelInfo` | `ModelInfo` | `ModelInfo` |
| Resolved route | `ResolvedModelRoute` | `ResolvedModelRoute` | `ResolvedModelRoute` | `ResolvedModelRoute` | `ResolvedModelRoute` |
| Reconciliation result | `CatalogReconciliation` | `CatalogReconciliation` | `CatalogReconciliation` | `CatalogReconciliation` | `CatalogReconciliation` |
| Resolve one model | `resolve_model_route` | `resolveModelRoute` | `resolve_model_route` | `ModelRouter.resolveModelRoute` | `ResolveModelRoute` |
| Reject ambiguous routes | `refuse_ambiguous_routes` | `refuseAmbiguousRoutes` | `refuse_ambiguous_routes` | `ModelRouter.refuseAmbiguousRoutes` | `RefuseAmbiguousRoutes` |
| Reconcile catalog | `reconcile_catalog` | `reconcileCatalog` | `reconcile_catalog` | `ModelRouter.reconcileCatalog` | `ReconcileCatalog` |

## Embeddings

| Concept | Rust | TypeScript | Python | Java / Kotlin | Go |
| --- | --- | --- | --- | --- | --- |
| Interface | `Embedder` | `Embedder` | `Embedder` | `Embedder` | `Embedder` |
| Call | `embed` | `embed` | `embed` | `embed` | `Embed` |
| Request | `EmbeddingRequest::new` + `with_*` | `EmbeddingRequest` | `EmbeddingRequest(...)` | `new EmbeddingRequest(...)` + `with*` | `EmbeddingRequest{...}` |
| Response | `EmbeddingResponse` | `EmbeddingResponse` | `EmbeddingResponse` | `EmbeddingResponse` | `EmbeddingResponse` |
| Embedding vector | `Vec<f32>` | `Float32Array` | `list[float]` | `float[]` | `[]float32` |
| Token count | `EmbeddingUsage` | `{ input_tokens }` | `EmbeddingUsage` | `EmbeddingUsage` | `*EmbeddingUsage` |

## Transcription

| Concept | Rust | TypeScript | Python | Java / Kotlin | Go |
| --- | --- | --- | --- | --- | --- |
| Interface | `Transcriber` | `Transcriber` | `Transcriber` | `Transcriber` | `Transcriber` |
| Call | `transcribe` | `transcribe` | `transcribe` | `transcribe` | `Transcribe` |
| Request | `TranscriptionRequest::new` + `with_*` | `TranscriptionRequest` | `TranscriptionRequest(...)` | `new TranscriptionRequest(...)` + `with*` | `TranscriptionRequest{...}` |
| Response | `TranscriptionResponse` | `TranscriptionResponse` | `TranscriptionResponse` | `TranscriptionResponse` | `TranscriptionResponse` |
| Transcript segment | `TranscriptSegment` | `TranscriptSegment` | `TranscriptSegment` | `TranscriptSegment` | `TranscriptSegment` |
| Transcript word | `TranscriptWord` | `TranscriptWord` | `TranscriptWord` | `TranscriptWord` | `TranscriptWord` |
| Usage counts | `TranscriptionUsage` | `TranscriptionUsage` | `TranscriptionUsage` | `TranscriptionUsage` | `*TranscriptionUsage` |

## Images

| Concept | Rust | TypeScript | Python | Java / Kotlin | Go |
| --- | --- | --- | --- | --- | --- |
| Interface | `ImageGenerator` | `ImageGenerator` | `ImageGenerator` | `ImageGenerator` | `ImageGenerator` |
| Call | `generate_image` | `generateImage` | `generate_image` | `generateImage` | `GenerateImage` |
| Request | `ImageRequest::new` + `with_*` | `ImageRequest` | `ImageRequest(...)` | `ImageRequest.builder(...)` | `ImageRequest{...}` |
| Size | `ImageSize` | `ImageSize` | `ImageSize` | `ImageSize` | `*ImageSize` |
| Background | `ImageBackground` | `ImageBackground` | `ImageBackground` | `ImageBackground` | `*ImageBackground` |
| Format | `ImageFormat` | `ImageFormat` | `ImageFormat` | `ImageFormat` | `*ImageFormat` |
| Response | `ImageResponse` | `ImageResponse` | `ImageResponse` | `ImageResponse` | `ImageResponse` |
| Generated image | `GeneratedImage` | `GeneratedImage` | `GeneratedImage` | `GeneratedImage` | `GeneratedImage` |
| Image bytes | `Vec<u8>` | `Uint8Array` | `bytes` | `byte[]` | `[]byte` |
| Usage counts | `ImageUsage` | `ImageUsage` | `ImageUsage` | `ImageUsage` | `*ImageUsage` |

## Text-to-speech

| Concept | Rust | TypeScript | Python | Java / Kotlin | Go |
| --- | --- | --- | --- | --- | --- |
| Interface | `SpeechGenerator` | `SpeechGenerator` | `SpeechGenerator` | `SpeechGenerator` | `SpeechGenerator` |
| Call | `generate_speech` | `generateSpeech` | `generate_speech` | `generateSpeech` | `GenerateSpeech` |
| Request | `SpeechRequest::new` + `with_*` | `SpeechRequest` | `SpeechRequest(...)` | `SpeechRequest.builder(...)` | `SpeechRequest{...}` |
| Format | `SpeechFormat` | `SpeechFormat` | `SpeechFormat` | `SpeechFormat` | `SpeechFormat` |
| Response | `SpeechResponse` | `SpeechResponse` | `SpeechResponse` | `SpeechResponse` | `SpeechResponse` |
| Audio bytes | `Vec<u8>` | `Uint8Array` | `bytes` | `byte[]` | `[]byte` |
| Usage counts | `SpeechUsage` | `SpeechUsage` | `SpeechUsage` | `SpeechUsage` | `*SpeechUsage` |
| Streaming call | `generate_speech_stream` | `generateSpeechStream` | `generate_speech_stream` | `generateSpeechStream` | `GenerateSpeechStream` |
| Stream | `SpeechStream` | `SpeechStream` | `SpeechStream` | `SpeechStream` | `*SpeechStream` |
| Custom speech stream | `Box::pin` of any `Stream` | Any `AsyncIterable`, such as an `async function*` | A subclass of `SpeechStream` | A class that implements `SpeechStream` | `NewSpeechStream(ctx, chunks)` |
| Chunk | `SpeechChunk` | `SpeechChunk` | `SpeechChunk` | `SpeechChunk` | `SpeechChunk` |
| Audio chunk | `SpeechChunk::Audio` | `{ kind: "audio" }` | `SpeechAudioChunk` | `SpeechChunk.Audio` | `SpeechAudioChunk` |
| End chunk | `SpeechChunk::End` | `{ kind: "end" }` | `SpeechEndChunk` | `SpeechChunk.End` | `SpeechEndChunk` |

## Decisions

| Concept | Rust | TypeScript | Python | Java / Kotlin | Go |
| --- | --- | --- | --- | --- | --- |
| Interface | `Decider` | `Decider` | `Decider` | `Decider` | `Decider` |
| Call | `decide` | `decide` | `decide` | `decide` | `Decide` |
| Capabilities | `DecisionCapabilities` | `DecisionCapabilities` | `DecisionCapabilities` | `DecisionCapabilities` | `DecisionCapabilities` |
| Request | `DecisionRequest::new` + `with_provider_options` | `DecisionRequest` | `DecisionRequest(...)` | `new DecisionRequest(...)` + `withProviderOptions` | `DecisionRequest{...}` |
| State union | `DecisionState` | `DecisionState` | `DecisionState` | `DecisionState` | `DecisionState` |
| Text state | `DecisionState::text` | `{ kind: "text" }` | `TextState` | `DecisionState.text` | `TextState` |
| JSON state | `DecisionState::json` | `{ kind: "json" }` | `JsonState` | `DecisionState.json` | `JSONState` |
| Parts state | `DecisionState::parts` | `{ kind: "parts" }` | `PartsState` | `DecisionState.parts` | `PartsState` |
| State part union | `StatePart::text`, `json`, `image` | `StatePart` (`{ kind: "text" \| "json" \| "image" }`) | `StatePart` (`TextPart`, `JsonPart`, `ImagePart`) | `StatePart.text`, `json`, `image` | `StatePart` (`TextPart`, `JSONPart`, `ImagePart`) |
| Question union | `Question` | `Question` | `Question` | `Question` | `Question` |
| Yes/no question | `Question::yes_no`, or `Question::YesNo { .. }` with `true_means`, `false_means` | `{ kind: "yes_no" }` | `YesNoQuestion` | `Question.yesNo` + `withDefinitions` | `YesNoQuestion` |
| Choice question | `Question::choice` | `{ kind: "choice" }` | `ChoiceQuestion` | `Question.choice` | `ChoiceQuestion` |
| Score question | `Question::score` | `{ kind: "score" }` | `ScoreQuestion` | `Question.score` | `ScoreQuestion` |
| Choice option | `ChoiceOption::new` + `with_description` | `ChoiceOption` | `ChoiceOption` | `ChoiceOption.of` + `withDescription` | `ChoiceOption` |
| Question kind enum | `QuestionType` | `QuestionType` | `QuestionType` | `QuestionType` | `QuestionType` |
| Kind of a question | `question.question_type()` | `question.kind` | `question_type(question)` | `question.type()` | `question.QuestionType()` |
| Set of question kinds | `BTreeSet<QuestionType>` | `ReadonlySet<QuestionType>` | `frozenset[QuestionType]` | `Set<QuestionType>` | `QuestionTypeSet` |
| Response | `DecisionResponse` | `DecisionResponse` | `DecisionResponse` | `DecisionResponse` | `*DecisionResponse` |
| Answer by id | `answer(id)` (`Option`) | `decisionAnswer(response, id)` | `answer(id)` (or `None`) | `answer(id)` (`Optional`) | `Answer(id)` (and a `bool`) |
| Answer union | `Answer` | `Answer` | `Answer` | `Answer` | `Answer` |
| Yes/no answer | `Answer::YesNo` | `{ kind: "yes_no" }` | `YesNoAnswer` | `Answer.YesNo` | `YesNoAnswer` |
| Choice answer | `Answer::Choice` | `{ kind: "choice" }` | `ChoiceAnswer` | `Answer.Choice` | `ChoiceAnswer` |
| Score answer | `Answer::Score` | `{ kind: "score" }` | `ScoreAnswer` | `Answer.Score` | `ScoreAnswer` |
| Refused answer | `Answer::Refused` | `{ kind: "refused" }` | `RefusedAnswer` | `Answer.Refused` | `RefusedAnswer` |
| Option probability | `ChoiceProbability` | `ChoiceProbability` | `ChoiceProbability` | `ChoiceProbability` | `ChoiceProbability` |
| Usage counts | `DecisionUsage` | `DecisionUsage` | `DecisionUsage` | `DecisionUsage` | `*DecisionUsage` |
| Settled cost and receipt | `upstream_route` | `upstream_route` | `upstream_route` | `upstreamRoute()` | `UpstreamRoute` |
| Request preflight | `check_decision_request` | `checkDecisionRequest` | `check_decision_request` | `Decisions.checkRequest` | `CheckDecisionRequest` |
| Parse a response body | `parse_decision` | `parseDecision` | `parse_decision` | `Decisions.parse` | `ParseDecision` |
| Limits of a request | `MAX_CHOICE_OPTIONS`, `MAX_SCORE_LEVELS`, `MAX_STATE_DEPTH`, `MAX_QUESTION_ID_LEN` | `MAX_CHOICE_OPTIONS`, `MAX_SCORE_LEVELS`, `MAX_STATE_DEPTH`, `MAX_QUESTION_ID_LEN` | `MAX_CHOICE_OPTIONS`, `MAX_SCORE_LEVELS`, `MAX_STATE_DEPTH`, `MAX_QUESTION_ID_LEN` | `Decisions.MAX_CHOICE_OPTIONS`, `MAX_SCORE_LEVELS`, `MAX_STATE_DEPTH`, `MAX_QUESTION_ID_LEN` | `MaxChoiceOptions`, `MaxScoreLevels`, `MaxStateDepth`, `MaxQuestionIDLen` |

## Structured output helpers

Java schema helpers live in `io.descoped.llm.client.schema`.

| Concept | Rust | TypeScript | Python | Java / Kotlin | Go |
| --- | --- | --- | --- | --- | --- |
| Validate against the cross-provider dialect | `validate_dialect` | `validateDialect` | `validate_dialect` | `SchemaValidator.validateDialect` | `ValidateDialect` |
| Dialect violation value | `DialectViolation` | `DialectViolation` | `DialectViolation` | `DialectViolation` | `DialectViolation` |
| OpenAI strict predicate | `is_strict_conformant` | `isStrictConformant` | `is_strict_conformant` | `SchemaValidator.isStrictConformant` | `IsStrictConformant` |
| Build tool coercion | `coerce_via_tool_use` | `coerceViaToolUse` | `coerce_via_tool_use` | `ToolCoercion.coerceViaToolUse` | `CoerceViaToolUse` |
| Extract coerced output | `extract_coerced_response` | `extractCoercedResponse` | `extract_coerced_response` | `ToolCoercion.extractCoercedResponse` | `ExtractCoercedResponse` |

## Egress, options and observer

Java egress helpers live in `io.descoped.llm.client.egress`, and observer types live in
`io.descoped.llm.client.observer`.

In TypeScript, `ClientOptions` keys use camelCase with `Ms` suffixes. Observer event records (`AttemptEndEvent`,
`CallEndEvent`, `RetryWait`) use snake_case fields matching the JSON format.

| Concept | Rust | TypeScript | Python | Java / Kotlin | Go |
| --- | --- | --- | --- | --- | --- |
| Client options type | `ClientOptions` | `ClientOptions` | `ClientOptions` | `ClientOptions` | `ClientOptions` |
| Default options | `ClientOptions::default()` | `{}` (`resolveClientOptions`, `ResolvedClientOptions`) | `ClientOptions()` | `ClientOptions.DEFAULTS` | `DefaultClientOptions()` |
| Timeout fields | `connect_timeout`, `unary_deadline`, `awaiting_response`, `stream_idle` | `connectTimeoutMs`, `unaryDeadlineMs`, `awaitingResponseMs`, `streamIdleMs` | `connect_timeout`, `unary_deadline`, `awaiting_response`, `stream_idle` | `connectTimeout`, `unaryDeadline`, `awaitingResponse`, `streamIdle` | `ConnectTimeout`, `UnaryDeadline`, `AwaitingResponse`, `StreamIdle` |
| Retry policy and limiter fields | `retry_policy`, `limiter` | `retryPolicy`, `limiter` | `retry_policy`, `limiter` | `retryPolicy`, `limiter` | `RetryPolicy`, `Limiter` |
| OpenRouter options | `openrouter_referer`, `openrouter_title`, `openrouter_provider_preferences` | `openrouterReferer`, `openrouterTitle`, `openrouterProviderPreferences` | `openrouter_referer`, `openrouter_title`, `openrouter_provider_preferences` | `openrouterReferer`, `openrouterTitle`, `openrouterProviderPreferences` | `OpenRouterReferer`, `OpenRouterTitle`, `OpenRouterProviderPreferences` |
| Chat capability override | `chat_capabilities_override` | `chatCapabilitiesOverride` | `chat_capabilities_override` | `chatCapabilitiesOverride` | `ChatCapabilitiesOverride` |
| Trust anchors | `trust_anchors_pem` | `trustAnchorsPem` | `trust_anchors_pem` | `trustAnchorsPem` | `TrustAnchorsPEM` |
| Client identity option | `client_identity` | `clientIdentity` | `client_identity` | `clientIdentity` | `ClientIdentity` |
| Client identity | `ClientIdentity::new` | `ClientIdentity.fromPem` | `ClientIdentity(chain, key)` | `ClientIdentity.of` | `NewClientIdentity` |
| Trace context option | `trace_context` (`Arc<dyn TraceContextSource>`) | `traceContext` (function) | `trace_context` (function) | `traceContext` (`TraceContextSource`) | `TraceContext` (function) |
| Trace context | `TraceContext` | `TraceContext` | `TraceContext` | `TraceContext` | `TraceContext` |
| Observer option | `observer` | `observer` | `observer` | `observer` | `Observer` |
| Safe header allowlist | `capture_safe_headers` | `captureSafeHeaders` | `capture_safe_headers` | `SafeHeaders.capture` | `CaptureSafeHeaders` |
| Observer hook | `LlmObserver` | `LlmObserver` | `LlmObserver` | `LlmObserver` | `LlmObserver` |
| Per-attempt callback | `on_attempt_end` | `onAttemptEnd` | `on_attempt_end` | `onAttemptEnd` | `OnAttemptEnd` |
| Per-call callback | `on_call_end` | `onCallEnd` | `on_call_end` | `onCallEnd` | `OnCallEnd` |
| Attempt event | `AttemptEndEvent` | `AttemptEndEvent` | `AttemptEndEvent` | `AttemptEndEvent` | `AttemptEndEvent` |
| Call event | `CallEndEvent` | `CallEndEvent` | `CallEndEvent` | `CallEndEvent` | `CallEndEvent` |
| Retry wait | `RetryWait` | `RetryWait` | `RetryWait` | `RetryWait` | `RetryWait` |
| Retry wait source | `RetrySource` | `RetrySource` (`"retry_after" \| "backoff"`) | `RetrySource` | `RetrySource` | `RetrySource` |
| Per-attempt limiter queue wait | `queued_ms` | `queued_ms` | `queued_ms` | `queuedMs` | `QueuedMs` |
| Operation enum | `Operation` | `Operation` | `Operation` | `Operation` | `Operation` |
| Call outcome enum | `CallOutcome` | `CallOutcome` | `CallOutcome` | `CallOutcome` | `CallOutcome` |

## Retry policy and limiter

See [Retries and timeouts](retries-and-timeouts.md) and [Limiters](limiters.md) for behavioural contracts. Java retry
policies live in `io.descoped.llm.client.egress` and limiter types in `io.descoped.llm.client.limiter`. Rust, Java, and
Go represent durations with native `Duration` types; TypeScript and Python use integer millisecond (`_ms`) fields on
`RetryContext`, `RetryDecision`, and `AttemptOutcome`, while Python policy and limiter parameters are `float` seconds.

| Concept | Rust | TypeScript | Python | Java / Kotlin | Go |
| --- | --- | --- | --- | --- | --- |
| Retry policy interface | `RetryPolicy` (trait) | `RetryPolicy` | `RetryPolicy` (Protocol) | `RetryPolicy` | `RetryPolicy` |
| Decide method | `decide` | `decide` | `decide` | `decide` | `Decide` |
| Success hook (optional) | `on_success` (default method) | `onSuccess?` | `on_success` (looked up when present) | `onSuccess` (default method) | `OnSuccess` (optional `SuccessRecorder` interface) |
| Failed attempt context | `RetryContext` | `RetryContext` | `RetryContext` | `RetryContext` | `RetryContext` |
| Elapsed time and delay hint | `elapsed`, `retry_after` | `elapsed_ms`, `retry_after_ms` | `elapsed_ms`, `retry_after_ms` | `elapsed()`, `retryAfter()` | `Elapsed`, `RetryAfter` |
| Decision union | `RetryDecision` | `RetryDecision` | `RetryDecision` | `RetryDecision` | `RetryDecision` |
| Stop decision | `RetryDecision::Stop` | `{ kind: "stop" }` | `RetryDecisionStop()` | `RetryDecision.stop()` | `RetryDecisionStop{}` |
| Retry decision | `RetryDecision::Retry { delay, source }` | `{ kind: "retry", delay_ms, source }` | `RetryDecisionRetry(delay_ms, source)` | `RetryDecision.retry(delay, source)` | `RetryDecisionRetry{Delay, Source}` |
| Default policy | `RateLimitRetry::default()`, `RateLimitRetry::new(params)` | `new RateLimitRetry(params?)` | `RateLimitRetry(...)` | `new RateLimitRetry()`, `new RateLimitRetry(params)` | `RateLimitRetry` (`NewRateLimitRetry(params)`) |
| Resilient policy | `ResilientRetry::new(params, max_elapsed, budget)` | `new ResilientRetry({ ..., maxElapsedMs })` (`ResilientRetryParams`) | `ResilientRetry(..., max_elapsed=...)` | `new ResilientRetry(params, maxElapsed, budget)` | `ResilientRetry` (`NewResilientRetry(params, maxElapsed, budget)`) |
| Retry budget parameters | `RetryBudgetParams` (`capacity`, `retry_cost`, `success_credit`; `RetryBudgetParams::default()`) | `budgetCapacity`, `budgetRetryCost`, `budgetSuccessCredit` | `budget_capacity`, `budget_retry_cost`, `budget_success_credit` | `RetryBudgetParams` (`capacity`, `retryCost`, `successCredit`; `RetryBudgetParams.DEFAULTS`) | `RetryBudgetParams` (`Capacity`, `RetryCost`, `SuccessCredit`; `DefaultRetryBudgetParams()`) |
| No retries | `NoRetry` | `new NoRetry()` | `NoRetry()` | `NoRetry.INSTANCE` | `NoRetry{}` |
| Shared policy parameters | `RetryParams` (`RetryParams::default()`) | `RetryParams` | keyword arguments | `RetryParams` (`RetryParams.DEFAULTS`, `RetryParams.builder()`) | `RetryParams` (`DefaultRetryParams()`) |
| Parameter names | `max_retries`, `backoff_base`, `backoff_ceiling`, `max_retry_after`, `random` | `maxRetries`, `backoffBaseMs`, `backoffCeilingMs`, `maxRetryAfterMs`, `random` | `max_retries`, `backoff_base`, `backoff_ceiling`, `max_retry_after`, `random` | `maxRetries`, `backoffBase`, `backoffCeiling`, `maxRetryAfter`, `random` | `MaxRetries`, `BackoffBase`, `BackoffCeiling`, `MaxRetryAfter`, `Random` |
| Default random source | `default_random` (`RandomSource`) | `Math.random` | `random.random` | `ThreadLocalRandom` | `DefaultRandom` |
| Limiter interface | `Limiter` (async trait) | `Limiter` | `Limiter` (Protocol) | `Limiter` | `Limiter` |
| Admit an attempt | `acquire(&info, &cancel)` | `acquire(info, signal?)` | `acquire(info, cancel)` | `acquire(info, cancel)` (blocking) | `Acquire(ctx, info)` |
| Concurrency permit | `Permit` (`release`) | `Permit` (`release`) | `Permit` (`release`) | `Permit` (`release`) | `Permit` (`Release`) |
| Call metadata | `CallInfo` | `CallInfo` | `CallInfo` | `CallInfo` | `CallInfo` |
| Attempt outcome | `AttemptOutcome` | `AttemptOutcome` | `AttemptOutcome` | `AttemptOutcome` | `AttemptOutcome` |
| Built-in AIMD limiter | `AimdLimiter::default()`, `AimdLimiter::new(params)` | `new AimdLimiter(params?)` | `AimdLimiter(params=None)` | `new AimdLimiter()`, `new AimdLimiter(params)` | `AimdLimiter` (`NewAimdLimiter(params)`) |
| Limiter parameters | `AimdParams` (`AimdParams::default()`) | `AimdParams` | `AimdParams` | `AimdParams` (`AimdParams.DEFAULTS`, `AimdParams.builder()`) | `AimdParams` (`DefaultAimdParams()`) |
| Limiter parameter names | `initial_limit`, `max_pause`, `max_queue_wait`, ... | `initialLimit`, `maxPauseMs`, `maxQueueWaitMs`, ... | `initial_limit`, `max_pause`, `max_queue_wait`, ... | `initialLimit`, `maxPause`, `maxQueueWait`, ... | `InitialLimit`, `MaxPause`, `MaxQueueWait`, ... |
| Configured parameters | `params()`; `max_elapsed()`, `budget_params()` on `ResilientRetry` | `params` | A property per policy parameter; `params` on `AimdCore` and `AimdLimiter` | `params()`; `maxElapsed()`, `budget()` on `ResilientRetry` | `Params()`; `MaxElapsed()`, `BudgetParams()` on `*ResilientRetry` |
| Limiter key | `AimdKey::ProviderModel`, `AimdKey::Provider` | `AimdKey` (`"provider_model"`, `"provider"`) | `AimdKey.PROVIDER_MODEL`, `AimdKey.PROVIDER` | `AimdKey.PROVIDER_MODEL`, `AimdKey.PROVIDER` | `AimdKey`: `AimdKeyProviderModel`, `AimdKeyProvider` |
| State machine | `AimdCore::default()`, `AimdCore::new(params)` | `new AimdCore(params?)` | `AimdCore(params=None)` | `new AimdCore(params)` | `AimdCore` (`NewAimdCore(params)`) |
| State machine methods | `try_acquire`, `release`, `advance`, `withdraw`, `snapshot` | `tryAcquire`, `release`, `advance`, `withdraw`, `snapshot` | `try_acquire`, `release`, `advance`, `withdraw`, `snapshot` | `tryAcquire`, `release`, `advance`, `withdraw`, `snapshot` | `TryAcquire`, `Release`, `Advance`, `Withdraw`, `Snapshot` |
| Admission result | `Admission::{Admitted, Queued, Refused}` | `Admission` (`{ kind: "admitted" \| "queued" \| "refused" }`) | `Admission`: `AdmissionAdmitted`, `AdmissionQueued`, `AdmissionRefused` | `Admission.Admitted`, `Admission.Queued`, `Admission.Refused` | `Admission`: `AdmissionAdmitted`, `AdmissionQueued`, `AdmissionRefused` |
| Step, refusal, and snapshot | `Step`, `Refusal`, `AimdSnapshot` | `Step`, `Refusal`, `AimdSnapshot` | `Step`, `Refusal`, `AimdSnapshot` | `Step`, `Refusal`, `AimdSnapshot` | `Step`, `Refusal`, `AimdSnapshot` |
| Rate limit reason | `RateLimitReason::{Rate, Quota, Limiter}` | `RateLimitReason` (`"rate" \| "quota" \| "limiter"`) | `RateLimitReason.RATE`, `.QUOTA`, `.LIMITER` | `RateLimitReason.RATE`, `.QUOTA`, `.LIMITER` | `RateLimitReasonRate`, `RateLimitReasonQuota`, `RateLimitReasonLimiter` |
| Reason on a rate-limit error | `RateLimited { reason, .. }` | `reason` | `RateLimitedErrorDetail.reason` | `RateLimited.reason()` | `RateLimitReason` field |
| Provider message on a rate-limit error | `RateLimited { message, .. }` | `message` | `RateLimitedErrorDetail.message` | `RateLimited.providerMessage()` | `Message` field |
| Parse delay hint | `parse_delay_hint` | `parseDelayHint` | `parse_delay_hint` | `RetryPolicy.parseDelayHint` | `ParseDelayHint` |
| Classify `429` reason | `rate_limit_reason` | `rateLimitReason` | `rate_limit_reason` | `RetryPolicy.rateLimitReason` | `RateLimitReasonFor` |
| Parse `429` body delay hint | `body_delay_hint` | `bodyDelayHint` (milliseconds) | `body_delay_hint` (milliseconds) | `RetryPolicy.bodyDelayHint` | `BodyDelayHint` (milliseconds) |

## Cassettes

Java cassette types live in `io.descoped.llm.client.cassette`.

| Concept | Rust | TypeScript | Python | Java / Kotlin | Go |
| --- | --- | --- | --- | --- | --- |
| Cassette document | `LlmCassette` | `LlmCassette` | `LlmCassette` | `LlmCassette` | `LlmCassette` |
| Recorded entry | `CassetteEntry` | `CassetteEntry` | `CassetteEntry` | `CassetteEntry` | `CassetteEntry` |
| Recording wrapper | `RecordingProvider` | `RecordingProvider` | `RecordingProvider` | `RecordingProvider` | `RecordingProvider` (`NewRecordingProvider`) |
| Export cassette | `into_cassette` | `toCassette` | `into_cassette` | `toCassette` | `IntoCassette` |
| Replay provider | `ReplayProvider` | `ReplayProvider` | `ReplayProvider` | `ReplayProvider` | `ReplayProvider` |
| Construct replay | `ReplayProvider::from_cassette` | `ReplayProvider.fromCassette` | `ReplayProvider.from_cassette` | `ReplayProvider.fromCassette` | `NewReplayProvider` |
| Request SHA-256 digest | `request_digest` | `requestDigest` | `request_digest` | `JcsCanonicalizer.requestDigest` | `RequestDigest` |
| RFC 8785 JCS serializer | `jcs_canonicalize` | `jcsCanonicalize` | `jcs_canonicalize` | `JcsCanonicalizer.canonicalize` | `JcsCanonicalize` |

## JSON form

Every request, response, chunk, `ModelSpec` and `ModelInfo` has the same [JSON form](responses.md#json-form) in every
language. In Java, `fromMap` also deserializes a request from a plain map. Errors support serialization only.

| Concept | Rust | TypeScript | Python | Java / Kotlin | Go |
| --- | --- | --- | --- | --- | --- |
| JSON value | `serde_json::Value` | `JsonValue` (`JsonObject`, `JsonArray`, `JsonPrimitive`) | `Any` | `JsonValue` (read and written with `JsonCodec`) | `any` |
| Serialize a request or a response | `serde_json::to_value` | `requestToJson`, `responseToJson`; for the other calls as in `embeddingRequestToJson`, `embeddingResponseToJson` | `to_dict()` | `toJson()` | `json.Marshal` |
| Deserialize a request or a response | `serde_json::from_value` | `parseLlmRequest`, `parseLlmResponse`; for the other calls as in `parseEmbeddingRequest`, `parseEmbeddingResponse` | `from_dict` | `fromJson` | `json.Unmarshal` |
| Serialize a chunk | `serde_json::to_value` | `streamingChunkToJson`, `speechChunkToJson` | `streaming_chunk_to_dict`, `speech_chunk_to_dict` | `toJson()` | `json.Marshal` |
| Deserialize a chunk | `serde_json::from_value` | `parseStreamingChunk`, `parseSpeechChunk` | `streaming_chunk_from_dict`, `speech_chunk_from_dict` | `StreamingChunk.fromJson`, `SpeechChunk.fromJson` | `UnmarshalStreamingChunk`, `UnmarshalSpeechChunk` |
| Serialize a `ModelSpec` or `ModelInfo` | `serde_json::to_value` | `modelSpecToJson`, `modelInfoToJson` | `to_dict()` | `toJson()` | `json.Marshal` |
| Deserialize a `ModelSpec` or `ModelInfo` | `serde_json::from_value` | `parseModelSpec`, `parseModelInfo` | `from_dict` | `fromJson` | `json.Unmarshal` |
| Serialize an error | `serde_json::to_value` | `toJSON()` of `LlmClientError` | `to_dict()` | `toJson()` | `json.Marshal` |

## Errors

Rust and Go return error values directly, while Python raises exception classes carrying a typed `.detail` attribute.
TypeScript and Java pair closed error data types with thrown `Error` or `RuntimeException` subclasses. Java error types
live in `io.descoped.llm.client.error`.

| Concept | Rust | TypeScript (data / thrown) | Python | Java (data / thrown) | Go |
| --- | --- | --- | --- | --- | --- |
| Provider call error | `LlmProviderError` | `LlmProviderError` / `LlmClientError` | `LlmProviderError` | `LlmProviderError` / `LlmProviderException` | `*LlmProviderError` |
| Timeout phase enum | `UpstreamTimeoutPhase` | `UpstreamTimeoutPhase` | `UpstreamTimeoutPhase` | `UpstreamTimeoutPhase` | `UpstreamTimeoutPhase` |
| Status of a provider error | `Option<u16>` | `status?: number` | `int \| None` | `@Nullable Integer` | `uint16`, `0` when absent |
| Profile validation error | `ProfileError` | `ProfileError` / `ProfileValidationError` | `ProfileError` | `ProfileError` / `ProfileException` | `*ProfileError` |
| Model routing error | `ModelRouteError` | `ModelRouteError` / `ModelRoutingError` | `ModelRouteError` | `ModelRouteError` / `ModelRouteException` | `*ModelRouteError` |
| Stream aggregator error | `AggregatorError` | `AggregatorError` / `StreamAggregatorError` | `AggregatorError` | `AggregatorError` / `AggregatorException` | `*AggregatorError` |
| Tool coercion error | `CoercionError` | `CoercionError` / `ToolCoercionError` | `CoercionError` | `CoercionError` / `CoercionException` | `*CoercionError` |
| Coercion of malformed output | `CoercionError::MalformedOutput` | `{ kind: "malformed_output" }` | `MalformedOutputDetail` | `CoercionError.MalformedOutput` | `CoercionErrMalformedOutput` |
| SSE line- and event-limit error | `SseParseError` | `SseParseError` / `SseParserError` | `SseParseError` | `SseParseError` / `SseParseException` | `ErrSSELineTooLong` / `ErrSSEEventTooLarge` |
| Dialect violation error | `DialectViolation` | `DialectViolation` / `SchemaDialectError` | `DialectViolationError` | `Optional<DialectViolation>` | `*DialectViolation` |

## Next

Each language page covers installation, idioms, and runnable examples for its ecosystem:

- [Rust](rust.md)
- [TypeScript](typescript.md)
- [Python](python.md)
- [Java and Kotlin](java.md)
- [Go](go.md)
- [Glossary](../glossary.md)
