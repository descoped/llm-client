package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * Immutable provider-agnostic LLM completion request ({@code spec/v0.1.md} §2.4).
 *
 * @param model caller-supplied model ID (non-empty)
 * @param messages ordered conversation messages
 * @param maxTokens caller-supplied maximum output token budget
 * @param tools optional tool definitions (default empty; duplicate names refused pre-flight)
 * @param toolChoice optional tool choice directive
 * @param responseFormat response format (default {@link ResponseFormat#AUTO})
 * @param sampling sampling controls (default {@link Sampling#EMPTY})
 * @param reasoning optional native reasoning effort
 * @param promptCaching ask the provider to cache the prompt (default {@code false}; omitted from
 *     the JSON form when {@code false})
 * @param providerTools tools the provider runs itself, each kind at most once (default empty;
 *     omitted from the JSON form when empty)
 * @param computerUse optional actions on a screen, which the caller carries out
 * @param providerOptions settings of the provider that the request has no field for, by its own
 *     names ({@code spec/v0.1.md} §7); default
 *     empty, omitted from the JSON form when empty
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record LlmRequest(
        String model,
        List<Message> messages,
        int maxTokens,
        List<ToolDefinition> tools,
        @Nullable ToolChoice toolChoice,
        ResponseFormat responseFormat,
        Sampling sampling,
        @Nullable ReasoningEffort reasoning,
        boolean promptCaching,
        List<ProviderTool> providerTools,
        @Nullable ComputerUse computerUse,
        JsonValue.JsonObject providerOptions) {

    private static final Set<String> KNOWN_FIELDS =
            Set.of(
                    "model",
                    "messages",
                    "max_tokens",
                    "tools",
                    "tool_choice",
                    "response_format",
                    "sampling",
                    "reasoning",
                    "prompt_caching",
                    "provider_tools",
                    "computer_use",
                    "provider_options");

    /** Compact constructor enforcing defaults and defensive immutable copies. */
    public LlmRequest {
        Objects.requireNonNull(model, "model");
        messages = List.copyOf(Objects.requireNonNull(messages, "messages"));
        tools = tools == null ? List.of() : List.copyOf(tools);
        responseFormat = responseFormat == null ? ResponseFormat.AUTO : responseFormat;
        sampling = sampling == null ? Sampling.EMPTY : sampling;
        providerTools = providerTools == null ? List.of() : List.copyOf(providerTools);
        providerOptions = providerOptions == null ? JsonValue.JsonObject.EMPTY : providerOptions;
    }

    /**
     * Returns a builder initialized with caller-supplied {@code model}, {@code messages}, and
     * {@code maxTokens}.
     *
     * @param model model ID
     * @param messages conversation messages
     * @param maxTokens maximum output tokens
     * @return builder
     */
    public static Builder builder(String model, List<Message> messages, int maxTokens) {
        return new Builder(model, messages, maxTokens);
    }

    /**
     * Serializes this request into canonical JSON (omitting absent optional fields).
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        JsonValue.JsonObject.Builder b = JsonValue.objectBuilder();
        b.put("model", model);
        List<JsonValue> msgList = new ArrayList<>(messages.size());
        for (Message m : messages) {
            msgList.add(m.toJson());
        }
        b.put("messages", JsonValue.array(msgList));
        b.put("max_tokens", maxTokens);
        List<JsonValue> toolList = new ArrayList<>(tools.size());
        for (ToolDefinition t : tools) {
            toolList.add(t.toJson());
        }
        b.put("tools", JsonValue.array(toolList));
        if (toolChoice != null) {
            b.put("tool_choice", toolChoice.toJson());
        }
        b.put("response_format", responseFormat.toJson());
        b.put("sampling", sampling.toJson());
        if (reasoning != null) {
            b.put("reasoning", reasoning.wireValue());
        }
        if (promptCaching) {
            b.put("prompt_caching", true);
        }
        if (!providerTools.isEmpty()) {
            b.put(
                    "provider_tools",
                    JsonValue.array(
                            providerTools.stream().<JsonValue>map(ProviderTool::toJson).toList()));
        }
        if (computerUse != null) {
            b.put("computer_use", computerUse.toJson());
        }
        if (!providerOptions.isEmpty()) {
            b.put("provider_options", providerOptions);
        }
        return b.build();
    }

    /**
     * Strictly parses an {@link LlmRequest} from a plain {@link Map}, refusing unknown fields.
     *
     * @param map plain parameter map
     * @return parsed request
     */
    public static LlmRequest fromMap(Map<String, ? extends @Nullable Object> map) {
        Objects.requireNonNull(map, "map");
        return fromJson(JsonValue.fromJava(map));
    }

    /**
     * Strictly parses an {@link LlmRequest} from JSON, refusing unknown fields on all nested types.
     *
     * @param value JSON object
     * @return parsed request
     */
    public static LlmRequest fromJson(JsonValue value) {
        JsonValue.JsonObject obj =
                value.asObject()
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "LlmRequest must be a JSON object")
                                                .toException());
        for (String key : obj.fields().keySet()) {
            if (!KNOWN_FIELDS.contains(key)) {
                throw new LlmProviderError.Configuration(
                                "unknown field '" + key + "' in LlmRequest")
                        .toException();
            }
        }
        String model =
                obj.getString("model")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "LlmRequest missing string field 'model'")
                                                .toException());
        JsonValue.JsonArray msgArr =
                obj.getArray("messages")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "LlmRequest missing array field 'messages'")
                                                .toException());
        List<Message> messages = new ArrayList<>(msgArr.size());
        for (JsonValue m : msgArr.elements()) {
            messages.add(Message.fromJson(m));
        }
        long maxTokensLong =
                obj.getLong("max_tokens")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "LlmRequest missing integer field 'max_tokens'")
                                                .toException());
        if (maxTokensLong < 0 || maxTokensLong > Integer.MAX_VALUE) {
            throw new LlmProviderError.Configuration(
                            "LlmRequest.max_tokens out of range: " + maxTokensLong)
                    .toException();
        }

        List<ToolDefinition> tools = List.of();
        JsonValue toolsVal = obj.get("tools");
        if (toolsVal != null && !toolsVal.isNull()) {
            JsonValue.JsonArray arr =
                    toolsVal
                            .asArray()
                            .orElseThrow(
                                    () ->
                                            new LlmProviderError.Configuration(
                                                            "LlmRequest.tools must be an array")
                                                    .toException());
            List<ToolDefinition> list = new ArrayList<>(arr.size());
            for (JsonValue item : arr.elements()) {
                list.add(ToolDefinition.fromJson(item));
            }
            tools = list;
        }

        ToolChoice toolChoice = null;
        JsonValue tcVal = obj.get("tool_choice");
        if (tcVal != null && !tcVal.isNull()) {
            toolChoice = ToolChoice.fromJson(tcVal);
        }

        ResponseFormat responseFormat = ResponseFormat.AUTO;
        JsonValue rfVal = obj.get("response_format");
        if (rfVal != null && !rfVal.isNull()) {
            responseFormat = ResponseFormat.fromJson(rfVal);
        }

        Sampling sampling = Sampling.EMPTY;
        JsonValue sVal = obj.get("sampling");
        if (sVal != null && !sVal.isNull()) {
            sampling = Sampling.fromJson(sVal);
        }

        ReasoningEffort reasoning = null;
        JsonValue rVal = obj.get("reasoning");
        if (rVal != null && !rVal.isNull()) {
            String rStr =
                    rVal.asString()
                            .orElseThrow(
                                    () ->
                                            new LlmProviderError.Configuration(
                                                            "LlmRequest.reasoning must be a string")
                                                    .toException());
            try {
                reasoning = ReasoningEffort.fromWireValue(rStr);
            } catch (IllegalArgumentException ex) {
                throw new LlmProviderError.Configuration(ex.getMessage()).toException();
            }
        }

        boolean promptCaching = false;
        JsonValue pcVal = obj.get("prompt_caching");
        if (pcVal != null && !pcVal.isNull()) {
            promptCaching =
                    pcVal.asBoolean()
                            .orElseThrow(
                                    () ->
                                            new LlmProviderError.Configuration(
                                                            "LlmRequest.prompt_caching must be a boolean")
                                                    .toException());
        }

        ComputerUse computerUse = null;
        JsonValue cuVal = obj.get("computer_use");
        if (cuVal != null && !cuVal.isNull()) {
            computerUse = ComputerUse.fromJson(cuVal);
        }

        JsonFields fields = new JsonFields(obj, "LlmRequest");
        return new LlmRequest(
                model,
                messages,
                (int) maxTokensLong,
                tools,
                toolChoice,
                responseFormat,
                sampling,
                reasoning,
                promptCaching,
                fields.optionalList("provider_tools", ProviderTool::fromJson),
                computerUse,
                Objects.requireNonNullElse(
                        fields.optionalObject("provider_options"), JsonValue.JsonObject.EMPTY));
    }

    /** Fluent builder for {@link LlmRequest}. */
    public static final class Builder {
        private final String model;
        private final List<Message> messages;
        private final int maxTokens;
        private List<ToolDefinition> tools = List.of();
        private @Nullable ToolChoice toolChoice;
        private ResponseFormat responseFormat = ResponseFormat.AUTO;
        private Sampling sampling = Sampling.EMPTY;
        private @Nullable ReasoningEffort reasoning;
        private boolean promptCaching;
        private List<ProviderTool> providerTools = List.of();
        private @Nullable ComputerUse computerUse;
        private JsonValue.JsonObject providerOptions = JsonValue.JsonObject.EMPTY;

        private Builder(String model, List<Message> messages, int maxTokens) {
            this.model = Objects.requireNonNull(model, "model");
            this.messages = List.copyOf(Objects.requireNonNull(messages, "messages"));
            this.maxTokens = maxTokens;
        }

        /**
         * Sets tool definitions.
         *
         * @param tools tool definitions
         * @return this builder
         */
        public Builder tools(@Nullable List<ToolDefinition> tools) {
            this.tools = tools == null ? List.of() : List.copyOf(tools);
            return this;
        }

        /**
         * Sets tool choice.
         *
         * @param toolChoice tool choice
         * @return this builder
         */
        public Builder toolChoice(@Nullable ToolChoice toolChoice) {
            this.toolChoice = toolChoice;
            return this;
        }

        /**
         * Sets response format.
         *
         * @param responseFormat response format
         * @return this builder
         */
        public Builder responseFormat(@Nullable ResponseFormat responseFormat) {
            this.responseFormat = responseFormat == null ? ResponseFormat.AUTO : responseFormat;
            return this;
        }

        /**
         * Sets sampling controls.
         *
         * @param sampling sampling controls
         * @return this builder
         */
        public Builder sampling(@Nullable Sampling sampling) {
            this.sampling = sampling == null ? Sampling.EMPTY : sampling;
            return this;
        }

        /**
         * Sets reasoning effort.
         *
         * @param reasoning reasoning effort
         * @return this builder
         */
        public Builder reasoning(@Nullable ReasoningEffort reasoning) {
            this.reasoning = reasoning;
            return this;
        }

        /**
         * Sets whether the provider is asked to cache the prompt.
         *
         * @param promptCaching {@code true} to cache the prompt
         * @return this builder
         */
        public Builder promptCaching(boolean promptCaching) {
            this.promptCaching = promptCaching;
            return this;
        }

        /**
         * Sets the tools the provider runs itself.
         *
         * @param providerTools provider tools, each kind at most once
         * @return this builder
         */
        public Builder providerTools(@Nullable List<ProviderTool> providerTools) {
            this.providerTools = providerTools == null ? List.of() : List.copyOf(providerTools);
            return this;
        }

        /**
         * Sets the actions on a screen that the model gets and the caller carries out.
         *
         * @param computerUse computer use
         * @return this builder
         */
        public Builder computerUse(@Nullable ComputerUse computerUse) {
            this.computerUse = computerUse;
            return this;
        }

        /**
         * Sets settings of the provider that the request has no field for; they cannot replace a
         * field.
         *
         * @param providerOptions the settings, by the provider's own names
         * @return this builder
         */
        public Builder providerOptions(JsonValue.JsonObject providerOptions) {
            this.providerOptions = providerOptions;
            return this;
        }

        /**
         * Builds the immutable {@link LlmRequest}.
         *
         * @return request
         */
        public LlmRequest build() {
            return new LlmRequest(
                    model,
                    messages,
                    maxTokens,
                    tools,
                    toolChoice,
                    responseFormat,
                    sampling,
                    reasoning,
                    promptCaching,
                    providerTools,
                    computerUse,
                    providerOptions);
        }
    }
}
