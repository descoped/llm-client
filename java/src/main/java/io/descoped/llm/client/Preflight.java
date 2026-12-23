package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.internal.adapters.AdapterSupport;
import io.descoped.llm.client.json.JsonValue;
import java.util.EnumSet;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.jspecify.annotations.Nullable;

/**
 * Normative pre-flight guards executed before any outbound HTTP call ({@code spec/v0.3.md} §2.5).
 */
public final class Preflight {
    /** Unicode {@code White_Space} or a control character, which no MCP server URL holds. */
    private static final Pattern SPACE_OR_CONTROL =
            Pattern.compile("[\\p{IsWhite_Space}\\p{Cc}]");

    private Preflight() {}

    /**
     * Runs all normative pre-flight guards in exact §2.5 order:
     * cancel -> model -> min_output_tokens -> duplicate tools -> tool_use capability ->
     * structured_outputs capability -> streaming capability -> sampling and reasoning checks ->
     * image and document blocks -> provider tool options -> strict tools -> computer use.
     *
     * @param chat the chat the request goes to
     * @param kind the kind of the provider that gave out {@code chat}
     * @param authMode the auth mode of that provider's credential
     * @param request completion request
     * @param streaming whether this is a streaming dispatch
     * @param cancel cooperative cancellation token
     * @throws io.descoped.llm.client.error.LlmProviderException on any pre-flight failure
     */
    public static void check(
            Chat chat,
            ProviderKind kind,
            ProviderAuthMode authMode,
            LlmRequest request,
            boolean streaming,
            CancellationToken cancel) {
        Objects.requireNonNull(chat, "chat");
        Objects.requireNonNull(kind, "kind");
        Objects.requireNonNull(authMode, "authMode");
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(cancel, "cancel");

        if (cancel.isCancelled()) {
            throw new LlmProviderError.Cancelled().toException();
        }
        if (kind == ProviderKind.SYSTEM_ONE) {
            throw new LlmProviderError.Configuration("a system_one provider has no chat")
                    .toException();
        }
        if (AdapterSupport.isBlank(request.model())) {
            throw new LlmProviderError.Configuration("request.model must not be empty")
                    .toException();
        }
        int minOut = chat.minOutputTokens();
        if (request.maxTokens() < minOut) {
            throw new LlmProviderError.Configuration(
                            "request.max_tokens ("
                                    + request.maxTokens()
                                    + ") is below min_output_tokens ("
                                    + minOut
                                    + ")")
                    .toException();
        }
        request.providerTools().forEach(Preflight::checkCounts);
        checkCitations(request);

        Set<String> seenTools = new HashSet<>(request.tools().size());
        for (ToolDefinition tool : request.tools()) {
            if (AdapterSupport.isBlank(tool.name())) {
                throw new LlmProviderError.Configuration("tool name must not be empty")
                        .toException();
            }
            if (!seenTools.add(tool.name())) {
                throw new LlmProviderError.Configuration(
                                "duplicate tool name '" + tool.name() + "'")
                        .toException();
            }
        }

        Set<ChatCapability> seenKinds = EnumSet.noneOf(ChatCapability.class);
        for (ProviderTool tool : request.providerTools()) {
            if (!seenKinds.add(tool.capability())) {
                throw new LlmProviderError.Configuration(
                                "each kind of provider tool may be given once")
                        .toException();
            }
        }

        Set<ChatCapability> caps = chat.capabilities();
        if (!request.tools().isEmpty() && !caps.contains(ChatCapability.TOOL_USE)) {
            throw new LlmProviderError.CapabilityUnsupported(ChatCapability.TOOL_USE)
                    .toException();
        }
        if (request.responseFormat() instanceof ResponseFormat.JsonSchema
                && !caps.contains(ChatCapability.STRUCTURED_OUTPUTS)) {
            throw new LlmProviderError.CapabilityUnsupported(
                            ChatCapability.STRUCTURED_OUTPUTS)
                    .toException();
        }
        if (streaming && !caps.contains(ChatCapability.STREAMING)) {
            throw new LlmProviderError.CapabilityUnsupported(ChatCapability.STREAMING)
                    .toException();
        }
        if (request.promptCaching() && !caps.contains(ChatCapability.PROMPT_CACHING)) {
            throw new LlmProviderError.CapabilityUnsupported(ChatCapability.PROMPT_CACHING)
                    .toException();
        }
        for (ProviderTool tool : request.providerTools()) {
            if (!caps.contains(tool.capability()) || !hasWireForm(kind, authMode, tool)) {
                throw new LlmProviderError.CapabilityUnsupported(tool.capability()).toException();
            }
        }
        if (request.computerUse() != null
                && !(caps.contains(ChatCapability.COMPUTER_USE)
                        && hasComputerUse(kind))) {
            throw new LlmProviderError.CapabilityUnsupported(ChatCapability.COMPUTER_USE)
                    .toException();
        }
        if (openingSystemMessages(request.messages()) > 1
                && !caps.contains(ChatCapability.MULTIPLE_OPENING_SYSTEM_MESSAGES)) {
            throw new LlmProviderError.CapabilityUnsupported(
                            ChatCapability.MULTIPLE_OPENING_SYSTEM_MESSAGES)
                    .toException();
        }
        if (hasLaterSystemMessage(request.messages())
                && !(caps.contains(ChatCapability.LATER_SYSTEM_MESSAGE)
                        && takesLaterSystemMessage(kind))) {
            throw new LlmProviderError.CapabilityUnsupported(ChatCapability.LATER_SYSTEM_MESSAGE)
                    .toException();
        }
        switch (kind) {
            case OPENAI -> {
                if (request.sampling().topK() != null) {
                    throw new LlmProviderError.Configuration(
                                    "sampling.top_k is not supported by OpenAI")
                            .toException();
                }
            }
            case GEMINI -> {
                if (request.reasoning() == ReasoningEffort.NONE) {
                    throw new LlmProviderError.Configuration(
                                    "reasoning none is not supported by Gemini: thinkingLevel cannot turn thinking off")
                            .toException();
                }
            }
            case ANTHROPIC -> {
                if (!request.sampling().equals(new Sampling(null, null, null))) {
                    throw new LlmProviderError.Configuration(
                                    "Anthropic's API has no temperature, top_p or top_k")
                            .toException();
                }
            }
            case OPENAI_COMPATIBLE, OPENROUTER, SYSTEM_ONE -> {}
        }
        checkReasoningBlocks(request);
        if (request.messages().isEmpty()) {
            throw new LlmProviderError.Configuration("request.messages must not be empty")
                    .toException();
        }
        for (Message message : request.messages()) {
            for (ContentBlock block : message.content()) {
                checkRole(message.role(), block);
                checkMedia(kind, authMode, message.role(), block);
            }
        }
        for (ProviderTool tool : request.providerTools()) {
            checkProviderTool(kind, authMode, request, tool);
        }
        checkDeferred(request);
        if (kind == ProviderKind.GEMINI
                && request.tools().stream().anyMatch(t -> Boolean.TRUE.equals(t.strict()))) {
            throw new LlmProviderError.Configuration(
                            "gemini has no strict tools: leave ToolDefinition.strict unset")
                    .toException();
        }
        checkComputerUse(kind, request);
        checkResultData(kind, request);
    }

    /**
     * Refuses a signed or encrypted {@code thinking} block that does not say who can read it (spec
     * §2.5, step 7).
     */
    private static void checkReasoningBlocks(LlmRequest request) {
        for (Message message : request.messages()) {
            for (ContentBlock block : message.content()) {
                if (block
                                instanceof
                                ContentBlock.Thinking(
                                        _, var signature, var encrypted, var provider)
                        && provider == null
                        && (isPresent(signature) || isPresent(encrypted))) {
                    throw new LlmProviderError.Configuration(
                                    "a thinking block with a signature or encrypted value needs its provider")
                            .toException();
                }
            }
        }
    }

    private static boolean isPresent(@Nullable String value) {
        return value != null && !value.isEmpty();
    }

    /**
     * How many {@code system} messages stand before the first {@code user} or {@code assistant}
     * message ({@code spec/v0.3.md} §2.4).
     */
    private static long openingSystemMessages(List<Message> messages) {
        return messages.stream().takeWhile(message -> message.role() == Role.SYSTEM).count();
    }

    /**
     * Whether a {@code system} message stands after the first {@code user} or {@code assistant}
     * message ({@code spec/v0.3.md} §2.4).
     */
    private static boolean hasLaterSystemMessage(List<Message> messages) {
        return messages.stream()
                .dropWhile(message -> message.role() == Role.SYSTEM)
                .anyMatch(message -> message.role() == Role.SYSTEM);
    }

    /**
     * Whether the provider's wire has a form for a later {@code system} message, whatever the
     * caller's capabilities say. Gemini's {@code contents} has only the roles {@code user} and
     * {@code model}.
     */
    private static boolean takesLaterSystemMessage(ProviderKind kind) {
        return switch (kind) {
            case OPENAI, OPENAI_COMPATIBLE, OPENROUTER, ANTHROPIC -> true;
            case GEMINI, SYSTEM_ONE -> false;
        };
    }

    /**
     * Whether the provider's wire has a form for computer use, whatever the caller's capabilities
     * say.
     */
    private static boolean hasComputerUse(ProviderKind kind) {
        return switch (kind) {
            case OPENAI, GEMINI, ANTHROPIC -> true;
            case OPENAI_COMPATIBLE, OPENROUTER, SYSTEM_ONE -> false;
        };
    }

    /** Refuses computer use this provider cannot be sent (spec §2.5, step 11). */
    private static void checkComputerUse(ProviderKind kind, LlmRequest request) {
        ComputerUse computerUse = request.computerUse();
        if (computerUse == null) {
            return;
        }
        switch (kind) {
            case ANTHROPIC -> {
                if (computerUse.environment() == ComputerEnvironment.MOBILE) {
                    throw new LlmProviderError.Configuration(
                                    "Anthropic's computer use has a desktop and a browser, no mobile")
                            .toException();
                }
            }
            case OPENAI -> {
                if (!computerUse.excludedActions().isEmpty()) {
                    throw new LlmProviderError.Configuration(
                                    "OpenAI's computer use takes no excluded_actions")
                            .toException();
                }
            }
            case GEMINI -> {
                if (request.toolChoice() instanceof ToolChoice.None) {
                    throw new LlmProviderError.Configuration(
                                    "Gemini uses the computer even when tool_choice is none; leave computer_use out")
                            .toException();
                }
            }
            case OPENAI_COMPATIBLE, OPENROUTER, SYSTEM_ONE -> {}
        }
    }

    /** Refuses a tool result whose own form this provider cannot be sent (spec §2.5, step 11). */
    private static void checkResultData(ProviderKind kind, LlmRequest request) {
        Map<String, String> toolsets = AdapterSupport.toolsetsById(request.messages());
        for (Message message : request.messages()) {
            for (ContentBlock block : message.content()) {
                if (block instanceof ContentBlock.ToolResult result) {
                    checkResultData(kind, result, toolsets.get(result.toolUseId()));
                }
            }
        }
    }

    private static void checkResultData(
            ProviderKind kind, ContentBlock.ToolResult result, @Nullable String toolset) {
        switch (kind) {
            case OPENAI_COMPATIBLE, OPENROUTER -> {
                if (result.data() != null) {
                    throw new LlmProviderError.Configuration(
                                    "this provider has no place for the data of a tool result")
                            .toException();
                }
            }
            case ANTHROPIC -> {
                if (result.data() != null && result.isError()) {
                    throw new LlmProviderError.Configuration(
                                    "Anthropic takes only text in an error result")
                            .toException();
                }
            }
            case OPENAI -> {
                boolean oneImage =
                        result.media().size() == 1
                                && result.media().getFirst() instanceof ContentBlock.Image
                                && result.output().isEmpty()
                                && !result.isError();
                if (AdapterSupport.OPENAI_COMPUTER_CALL.equals(toolset) && !oneImage) {
                    throw new LlmProviderError.Configuration(
                                    "the result of an OpenAI computer call is one image, with no text and no error")
                            .toException();
                }
            }
            case GEMINI, SYSTEM_ONE -> {}
        }
    }

    /**
     * Whether the provider's wire has a form for the tool (spec §7), whatever the caller's
     * capabilities say.
     */
    private static boolean hasWireForm(
            ProviderKind kind, ProviderAuthMode authMode, ProviderTool tool) {
        return switch (tool) {
            case ProviderTool.WebSearch _ ->
                    switch (kind) {
                        case OPENAI, GEMINI, ANTHROPIC, OPENROUTER -> true;
                        case OPENAI_COMPATIBLE, SYSTEM_ONE -> false;
                    };
            case ProviderTool.WebFetch _ ->
                    switch (kind) {
                        case GEMINI, ANTHROPIC, OPENROUTER -> true;
                        case OPENAI, OPENAI_COMPATIBLE, SYSTEM_ONE -> false;
                    };
            case ProviderTool.CodeExecution _ ->
                    switch (kind) {
                        case OPENAI, GEMINI, ANTHROPIC -> true;
                        case OPENROUTER, OPENAI_COMPATIBLE, SYSTEM_ONE -> false;
                    };
            case ProviderTool.FileSearch _ ->
                    switch (kind) {
                        case OPENAI, GEMINI -> true;
                        case ANTHROPIC, OPENROUTER, OPENAI_COMPATIBLE, SYSTEM_ONE -> false;
                    };
            case ProviderTool.Mcp _ ->
                    switch (kind) {
                        case OPENAI, ANTHROPIC -> true;
                        // Vertex AI has no MCP servers in generateContent.
                        case GEMINI -> authMode != ProviderAuthMode.GCP_ADC;
                        case OPENROUTER, OPENAI_COMPATIBLE, SYSTEM_ONE -> false;
                    };
            case ProviderTool.ToolSearch _ ->
                    switch (kind) {
                        case OPENAI, ANTHROPIC -> true;
                        case GEMINI, OPENROUTER, OPENAI_COMPATIBLE, SYSTEM_ONE -> false;
                    };
        };
    }

    /**
     * Refuses a deferred tool or MCP server without a tool search to load it (spec §2.5, step 9).
     */
    private static void checkDeferred(LlmRequest request) {
        boolean deferredTool =
                request.tools().stream().anyMatch(t -> Boolean.TRUE.equals(t.deferLoading()));
        boolean deferredServer = false;
        boolean searched = false;
        for (ProviderTool tool : request.providerTools()) {
            switch (tool) {
                case ProviderTool.Mcp(var servers) ->
                        deferredServer |=
                                servers.stream()
                                        .anyMatch(s -> Boolean.TRUE.equals(s.deferLoading()));
                case ProviderTool.ToolSearch _ -> searched = true;
                case ProviderTool.WebSearch _,
                        ProviderTool.WebFetch _,
                        ProviderTool.CodeExecution _,
                        ProviderTool.FileSearch _ -> {}
            }
        }
        if ((deferredTool || deferredServer) && !searched) {
            throw new LlmProviderError.Configuration(
                            "a tool or MCP server with defer_loading needs a tool_search provider tool to load it")
                    .toException();
        }
    }

    /** Refuses a negative count; an int holds none above the bound (spec §2.5, step 3). */
    private static void checkCounts(ProviderTool tool) {
        Stream<Integer> counts =
                switch (tool) {
                    case ProviderTool.WebSearch search -> Stream.of(search.maxUses());
                    case ProviderTool.WebFetch fetch ->
                            Stream.of(fetch.maxUses(), fetch.maxContentTokens());
                    case ProviderTool.FileSearch search -> Stream.of(search.maxResults());
                    case ProviderTool.CodeExecution _,
                            ProviderTool.Mcp _,
                            ProviderTool.ToolSearch _ -> Stream.empty();
                };
        if (counts.anyMatch(count -> count != null && count < 0)) {
            throw new LlmProviderError.Configuration(
                            "a count of a provider tool must not be negative")
                    .toException();
        }
    }

    /** Refuses a page or an offset of a citation that is outside its range (spec §2.5, step 3). */
    private static void checkCitations(LlmRequest request) {
        Stream<Long> integers =
                request.messages().stream()
                        .flatMap(message -> message.content().stream())
                        .filter(ContentBlock.Text.class::isInstance)
                        .flatMap(block -> ((ContentBlock.Text) block).citations().stream())
                        .flatMap(c -> Stream.of(c.page(), c.start(), c.end()));
        if (integers.anyMatch(n -> n != null && (n < 0 || n > JsonFields.MAX_INTEGER))) {
            throw new LlmProviderError.Configuration(
                            "the page, start and end of a citation must be from 0 to "
                                    + JsonFields.MAX_INTEGER)
                    .toException();
        }
    }

    /** Refuses a provider tool whose options this provider cannot be sent (spec §2.5, step 9). */
    private static void checkProviderTool(
            ProviderKind kind, ProviderAuthMode authMode, LlmRequest request, ProviderTool tool) {
        if (kind == ProviderKind.GEMINI && request.toolChoice() instanceof ToolChoice.None) {
            throw new LlmProviderError.Configuration(
                            "Gemini uses a provider tool even when tool_choice is none; leave the tool out")
                    .toException();
        }
        switch (tool) {
            case ProviderTool.WebTool web -> checkWebTool(kind, authMode, request, web);
            case ProviderTool.CodeExecution(var container) -> {
                if (container != null && container.isEmpty()) {
                    throw new LlmProviderError.Configuration(
                                    "code_execution.container must not be empty")
                            .toException();
                }
                if (container != null && kind == ProviderKind.GEMINI) {
                    throw new LlmProviderError.Configuration(
                                    "Gemini's code execution takes no container")
                            .toException();
                }
            }
            case ProviderTool.FileSearch(var stores, _, var filter) -> {
                if (stores.isEmpty() || stores.contains("")) {
                    throw new LlmProviderError.Configuration(
                                    "file_search needs at least one store, and none may be empty")
                            .toException();
                }
                if (kind == ProviderKind.OPENAI && filter instanceof JsonValue.JsonString) {
                    throw new LlmProviderError.Configuration(
                                    "OpenAI's file_search.filter is a JSON object")
                            .toException();
                }
                if (kind == ProviderKind.GEMINI && filter instanceof JsonValue.JsonObject) {
                    throw new LlmProviderError.Configuration(
                                    "Gemini's file_search.filter is a string")
                            .toException();
                }
            }
            case ProviderTool.Mcp(var servers) -> checkMcp(kind, servers);
            case ProviderTool.ToolSearch _ -> {}
        }
    }

    private static void checkMcp(ProviderKind kind, List<McpServer> servers) {
        if (servers.isEmpty()) {
            throw new LlmProviderError.Configuration("mcp needs at least one server")
                    .toException();
        }
        Set<String> names = new HashSet<>();
        for (McpServer server : servers) {
            if (AdapterSupport.isBlank(server.name())) {
                throw new LlmProviderError.Configuration("an MCP server's name must not be empty")
                        .toException();
            }
            if (!names.add(server.name())) {
                throw new LlmProviderError.Configuration(
                                "two MCP servers are named '" + server.name() + "'")
                        .toException();
            }
            if (!isHttpsUrl(server.url())) {
                throw new LlmProviderError.Configuration(
                                "MCP server '"
                                        + server.name()
                                        + "' needs an https:// URL with a host")
                        .toException();
            }
            List<String> tools = server.allowedTools();
            if (tools != null) {
                Set<String> seen = new HashSet<>();
                if (tools.isEmpty() || tools.stream().anyMatch(t -> t.isEmpty() || !seen.add(t))) {
                    throw new LlmProviderError.Configuration(
                                    "allowed_tools of MCP server '"
                                            + server.name()
                                            + "' must name each tool once, and at least one")
                            .toException();
                }
                if (kind == ProviderKind.GEMINI) {
                    throw new LlmProviderError.Configuration(
                                    "Gemini has no field for an MCP server's allowed tools")
                            .toException();
                }
            }
            ProviderCredential authorization = server.authorization();
            if (authorization != null
                    && (authorization.authMode() != ProviderAuthMode.OAUTH_BEARER
                            || authorization.isClosed())) {
                throw new LlmProviderError.Configuration(
                                "the authorization of MCP server '"
                                        + server.name()
                                        + "' must be an open oauth_bearer credential")
                        .toException();
            }
        }
    }

    /**
     * {@code https://} (the scheme in any case) and a non-empty authority, which ends at the first
     * {@code /}, {@code ?} or {@code #}, with no whitespace or control character anywhere (spec
     * §2.5, step 9).
     */
    private static boolean isHttpsUrl(String url) {
        if (SPACE_OR_CONTROL.matcher(url).find()) {
            return false;
        }
        int sep = url.indexOf("://");
        if (sep < 0) {
            return false;
        }
        String scheme = url.substring(0, sep);
        if (!scheme.chars().allMatch(c -> c < 0x80)
                || !scheme.toLowerCase(Locale.ROOT).equals("https")) {
            return false;
        }
        String rest = url.substring(sep + 3);
        int end = rest.length();
        for (int i = 0; i < rest.length(); i++) {
            char c = rest.charAt(i);
            if (c == '/' || c == '?' || c == '#') {
                end = i;
                break;
            }
        }
        return end > 0;
    }

    private static void checkWebTool(
            ProviderKind kind,
            ProviderAuthMode authMode,
            LlmRequest request,
            ProviderTool.WebTool tool) {
        List<String> allowed = tool.allowedDomains();
        List<String> blocked = tool.blockedDomains();
        if (allowed != null && blocked != null) {
            throw new LlmProviderError.Configuration(
                            "a provider tool takes allowed_domains or blocked_domains, not both")
                    .toException();
        }
        if ((allowed != null && allowed.isEmpty()) || (blocked != null && blocked.isEmpty())) {
            throw new LlmProviderError.Configuration(
                            "a provider tool's domain list must not be empty")
                    .toException();
        }
        TimeRange timeRange = null;
        if (tool instanceof ProviderTool.WebSearch(_, _, _, var location, var range)) {
            if (new UserLocation(null, null, null, null).equals(location)) {
                throw new LlmProviderError.Configuration("user_location needs at least one field")
                        .toException();
            }
            timeRange = range;
        }
        if (timeRange != null
                && (kind != ProviderKind.GEMINI || authMode == ProviderAuthMode.GCP_ADC)) {
            throw new LlmProviderError.Configuration(
                            "only the Gemini API's web search takes a time_range")
                    .toException();
        }
        switch (kind) {
            case GEMINI -> {
                if (!tool.equals(new ProviderTool.WebSearch(null, null, null, null, timeRange))
                        && !tool.equals(ProviderTool.webFetch())) {
                    throw new LlmProviderError.Configuration(
                                    "Gemini's web search takes only a time_range, and its web fetch no option")
                            .toException();
                }
            }
            case OPENAI -> {
                if (tool.maxUses() != null && request.providerTools().size() > 1) {
                    throw new LlmProviderError.Configuration(
                                    "OpenAI counts the calls of all its tools together; leave max_uses out beside another provider tool")
                            .toException();
                }
            }
            case OPENAI_COMPATIBLE, OPENROUTER, ANTHROPIC, SYSTEM_ONE -> {}
        }
    }

    /**
     * Refuses a block in a message of the wrong role (spec §2.5, step 8). What a {@code system} message
     * holds is checked when the request is built, and an image or a document by {@link #checkMedia}.
     */
    private static void checkRole(Role role, ContentBlock block) {
        switch (block) {
            case ContentBlock.Text _, ContentBlock.Image _, ContentBlock.Document _ -> {}
            case ContentBlock.ToolResult _ -> {
                if (role == Role.ASSISTANT) {
                    throw new LlmProviderError.Configuration(
                                    "a tool_result block belongs in a user message")
                            .toException();
                }
            }
            case ContentBlock.ToolUse _,
                    ContentBlock.Thinking _,
                    ContentBlock.RedactedThinking _,
                    ContentBlock.ProviderTool _ -> {
                if (role == Role.USER) {
                    throw new LlmProviderError.Configuration(
                                    "tool_use, thinking, redacted_thinking and provider_tool blocks belong in"
                                            + " assistant messages")
                            .toException();
                }
            }
        }
    }

    /** Refuses an image or a document no provider of this kind can be sent (spec §2.5, step 8). */
    private static void checkMedia(
            ProviderKind kind, ProviderAuthMode authMode, Role role, ContentBlock block) {
        switch (block) {
            case ContentBlock.Image(var source) -> {
                requireUser(role);
                switch (source) {
                    case MediaSource.Base64 _ -> AdapterSupport.checkImageSource(source);
                    case MediaSource.Url _ -> {
                        if (authMode == ProviderAuthMode.GCP_ADC) {
                            throw new LlmProviderError.Configuration(
                                            "Agent Platform needs the media type of an image by URL; send the image as base64 data")
                                    .toException();
                        }
                    }
                }
            }
            case ContentBlock.Document(var source, _) -> {
                requireUser(role);
                switch (source) {
                    case MediaSource.Base64(var mediaType, _) -> {
                        if (!mediaType.equals("application/pdf")) {
                            throw new LlmProviderError.Configuration(
                                            "a document must have the media type application/pdf")
                                    .toException();
                        }
                    }
                    case MediaSource.Url _ -> {
                        if (kind == ProviderKind.OPENAI_COMPATIBLE) {
                            throw new LlmProviderError.Configuration(
                                            "Chat Completions takes a PDF only as base64 data, not by URL")
                                    .toException();
                        }
                    }
                }
            }
            case ContentBlock.ToolResult(_, _, var isError, var media, _) -> {
                for (ContentBlock.Media item : media) {
                    checkResultMedia(kind, item, isError);
                    checkMedia(kind, authMode, role, item);
                }
            }
            case ContentBlock.Text _,
                    ContentBlock.ToolUse _,
                    ContentBlock.Thinking _,
                    ContentBlock.RedactedThinking _,
                    ContentBlock.ProviderTool _ -> {}
        }
    }

    /** Refuses media a tool result cannot carry to a provider of this kind (§2.5, step 8). */
    private static void checkResultMedia(
            ProviderKind kind, ContentBlock.Media media, boolean isError) {
        String refused =
                switch (kind) {
                    case OPENAI_COMPATIBLE ->
                            "Chat Completions takes only text in a tool result; send the file in a user message";
                    case OPENROUTER ->
                            switch (media) {
                                case ContentBlock.Image _ -> null;
                                case ContentBlock.Document _ ->
                                        "not every provider behind OpenRouter reads a document in a tool result; send it in a user message";
                            };
                    case ANTHROPIC -> isError ? "Anthropic takes only text in an error result" : null;
                    case OPENAI, GEMINI, SYSTEM_ONE -> null;
                };
        if (refused != null) {
            throw new LlmProviderError.Configuration(refused).toException();
        }
    }

    private static void requireUser(Role role) {
        if (role != Role.USER) {
            throw new LlmProviderError.Configuration(
                            "image and document blocks belong in user messages")
                    .toException();
        }
    }
}
