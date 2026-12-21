package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
import java.util.Set;

/**
 * Closed 11-variant safety/policy filter category sum type ({@code spec/v0.1.md} §2.4).
 */
public sealed interface SafetyCategory
        permits SafetyCategory.Safety,
                SafetyCategory.Recitation,
                SafetyCategory.Blocklist,
                SafetyCategory.ProhibitedContent,
                SafetyCategory.SensitivePii,
                SafetyCategory.MalformedToolCall,
                SafetyCategory.Cyber,
                SafetyCategory.Bio,
                SafetyCategory.FrontierLlm,
                SafetyCategory.GeneralHarms,
                SafetyCategory.Other {

    /** General safety refusal. */
    Safety SAFETY = new Safety();
    /** Recitation refusal. */
    Recitation RECITATION = new Recitation();
    /** Blocklist refusal. */
    Blocklist BLOCKLIST = new Blocklist();
    /** Prohibited content refusal. */
    ProhibitedContent PROHIBITED_CONTENT = new ProhibitedContent();
    /** Sensitive PII refusal. */
    SensitivePii SENSITIVE_PII = new SensitivePii();
    /** Malformed tool call refusal. */
    MalformedToolCall MALFORMED_TOOL_CALL = new MalformedToolCall();
    /** Cyber harm refusal. */
    Cyber CYBER = new Cyber();
    /** Bio harm refusal. */
    Bio BIO = new Bio();
    /** Frontier LLM policy refusal. */
    FrontierLlm FRONTIER_LLM = new FrontierLlm();
    /** General harms refusal. */
    GeneralHarms GENERAL_HARMS = new GeneralHarms();

    /**
     * Creates an {@link Other} safety category.
     *
     * @param reason vendor-specific refusal reason
     * @return other category
     */
    static Other other(String reason) {
        return new Other(reason);
    }

    /**
     * Serializes this category to JSON.
     *
     * @return JSON object
     */
    default JsonValue.JsonObject toJson() {
        return switch (this) {
            case Safety _ -> JsonValue.objectBuilder().put("kind", "safety").build();
            case Recitation _ -> JsonValue.objectBuilder().put("kind", "recitation").build();
            case Blocklist _ -> JsonValue.objectBuilder().put("kind", "blocklist").build();
            case ProhibitedContent _ ->
                    JsonValue.objectBuilder().put("kind", "prohibited_content").build();
            case SensitivePii _ -> JsonValue.objectBuilder().put("kind", "sensitive_pii").build();
            case MalformedToolCall _ ->
                    JsonValue.objectBuilder().put("kind", "malformed_tool_call").build();
            case Cyber _ -> JsonValue.objectBuilder().put("kind", "cyber").build();
            case Bio _ -> JsonValue.objectBuilder().put("kind", "bio").build();
            case FrontierLlm _ -> JsonValue.objectBuilder().put("kind", "frontier_llm").build();
            case GeneralHarms _ -> JsonValue.objectBuilder().put("kind", "general_harms").build();
            case Other(var reason) ->
                    JsonValue.objectBuilder()
                            .put("kind", "other")
                            .put(Other.REASON_KEY, reason)
                            .build();
        };
    }

    /**
     * Strictly parses a {@link SafetyCategory} from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return safety category
     */
    static SafetyCategory fromJson(JsonValue value) {
        JsonValue.JsonObject obj =
                value.asObject()
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "SafetyCategory must be a JSON object")
                                                .toException());
        String kind =
                obj.getString("kind")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "SafetyCategory missing string field 'kind'")
                                                .toException());
        return switch (kind) {
            case "safety" -> {
                rejectUnknown(obj, Set.of("kind"));
                yield SAFETY;
            }
            case "recitation" -> {
                rejectUnknown(obj, Set.of("kind"));
                yield RECITATION;
            }
            case "blocklist" -> {
                rejectUnknown(obj, Set.of("kind"));
                yield BLOCKLIST;
            }
            case "prohibited_content" -> {
                rejectUnknown(obj, Set.of("kind"));
                yield PROHIBITED_CONTENT;
            }
            case "sensitive_pii" -> {
                rejectUnknown(obj, Set.of("kind"));
                yield SENSITIVE_PII;
            }
            case "malformed_tool_call" -> {
                rejectUnknown(obj, Set.of("kind"));
                yield MALFORMED_TOOL_CALL;
            }
            case "cyber" -> {
                rejectUnknown(obj, Set.of("kind"));
                yield CYBER;
            }
            case "bio" -> {
                rejectUnknown(obj, Set.of("kind"));
                yield BIO;
            }
            case "frontier_llm" -> {
                rejectUnknown(obj, Set.of("kind"));
                yield FRONTIER_LLM;
            }
            case "general_harms" -> {
                rejectUnknown(obj, Set.of("kind"));
                yield GENERAL_HARMS;
            }
            case "other" -> {
                rejectUnknown(obj, Set.of("kind", Other.REASON_KEY));
                String reason =
                        obj.getString(Other.REASON_KEY)
                                .orElseThrow(
                                        () ->
                                                new LlmProviderError.Configuration(
                                                                "SafetyCategory.other missing 'reason'")
                                                        .toException());
                yield new Other(reason);
            }
            default ->
                    throw new LlmProviderError.Configuration(
                                    "unknown SafetyCategory kind '" + kind + "'")
                            .toException();
        };
    }

    private static void rejectUnknown(JsonValue.JsonObject obj, Set<String> allowed) {
        for (String key : obj.fields().keySet()) {
            if (!allowed.contains(key)) {
                throw new LlmProviderError.Configuration(
                                "unknown field '" + key + "' in SafetyCategory")
                        .toException();
            }
        }
    }

    /** General safety refusal. */
    record Safety() implements SafetyCategory {}

    /** Recitation refusal. */
    record Recitation() implements SafetyCategory {}

    /** Blocklist refusal. */
    record Blocklist() implements SafetyCategory {}

    /** Prohibited content refusal. */
    record ProhibitedContent() implements SafetyCategory {}

    /** Sensitive PII refusal. */
    record SensitivePii() implements SafetyCategory {}

    /** Malformed tool call refusal. */
    record MalformedToolCall() implements SafetyCategory {}

    /** Cyber refusal. */
    record Cyber() implements SafetyCategory {}

    /** Bio refusal. */
    record Bio() implements SafetyCategory {}

    /** Frontier LLM refusal. */
    record FrontierLlm() implements SafetyCategory {}

    /** General harms refusal. */
    record GeneralHarms() implements SafetyCategory {}

    /**
     * Unmapped vendor safety refusal reason.
     *
     * @param reason vendor refusal reason
     */
    record Other(String reason) implements SafetyCategory {
        private static final String REASON_KEY = "reason";

        /** Compact constructor checking non-null reason. */
        public Other {
            Objects.requireNonNull(reason, REASON_KEY);
        }
    }
}
