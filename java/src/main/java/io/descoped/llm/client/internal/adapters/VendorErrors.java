package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.SafetyCategory;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.RateLimitReason;
import io.descoped.llm.client.internal.egress.HttpEgress;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import java.net.http.HttpHeaders;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * Errors as the vendors state them ({@code spec/v0.3.md} §7): the errors of OpenAI's dialect, and the
 * error object of any kind after a {@code 2xx} head.
 */
final class VendorErrors {
    /** The text of an error object that has no message. */
    private static final String NO_ERROR_MESSAGE = "upstream stream error";

    private static final HttpHeaders NO_HEADERS = HttpHeaders.of(Map.of(), (_, _) -> true);

    /** The codes of OpenAI's dialect that say the content policy refused the prompt. */
    private static final Set<String> REFUSED_PROMPT_CODES = Set.of(
            "moderation_blocked",
            "content_policy_violation",
            "image_content_policy_violation",
            "contentFilter",
            "content_filter");

    /** What the servers of OpenAI's dialect say when the input does not fit and no code says it. */
    private static final List<String> OVERFLOW_PHRASES =
            List.of(
                    "exceeds the available context size",
                    "maximum context length",
                    "maximum model length",
                    "longer than the model's context length",
                    "context window",
                    "n_ctx");

    private VendorErrors() {}

    /**
     * Refuses an answer, a page of a list or an event of a stream whose top-level {@code error} is an
     * object: the call fails with the error that object is, by the operation's own {@code classify}.
     */
    static void refuse(
            ProviderKind kind, JsonValue.JsonObject answer, HttpEgress.ErrorClassifier classify) {
        Optional<JsonValue.JsonObject> error = answer.getObject("error");
        if (error.isPresent()) {
            throw afterHead(kind, error.get(), classify).toException();
        }
    }

    /**
     * The error of an error object after a {@code 2xx} head: that of an answer with this body and the
     * status the object gives, without a delay hint.
     */
    static LlmProviderError afterHead(
            ProviderKind kind, JsonValue.JsonObject stated, HttpEgress.ErrorClassifier classify) {
        Map<String, JsonValue> fields = new LinkedHashMap<>(stated.fields());
        boolean hasMessage = stated.getString("message").isPresent();
        if (!hasMessage) {
            fields.put("message", JsonValue.of(NO_ERROR_MESSAGE));
        }
        JsonValue.JsonObject error = new JsonValue.JsonObject(fields);
        // Any other number counts as absent.
        int status =
                error.getLong("code")
                        .filter(code -> code >= 400 && code <= 599)
                        .map(Long::intValue)
                        .orElseGet(() -> namedStatus(kind, error).orElse(400));
        JsonValue body = JsonValue.objectBuilder().put("error", error).build();
        LlmProviderError classified =
                classify.classify(
                        new HttpEgress.ErrorResponse(
                                status,
                                NO_HEADERS,
                                JsonCodec.stringify(body).getBytes(StandardCharsets.UTF_8),
                                null,
                                kind,
                                true));
        // Without a message the provider sent no text.
        return !hasMessage && classified instanceof LlmProviderError.RateLimited(var reason, var hint, _)
                ? new LlmProviderError.RateLimited(reason, hint)
                : classified;
    }

    /** The status that the {@code code} or the {@code type} of an error object names. */
    private static OptionalInt namedStatus(ProviderKind kind, JsonValue.JsonObject error) {
        String code = AdapterSupport.nonEmpty(error, "code").orElse(null);
        String type = AdapterSupport.nonEmpty(error, "type").orElse(null);
        return switch (kind) {
            case OPENAI, OPENAI_COMPATIBLE, OPENROUTER -> {
                if (isContextOverflow(code, type, error.getString("message").orElse(""))) {
                    yield OptionalInt.of(400);
                }
                yield "rate_limit_exceeded".equals(code) || "rate_limit_error".equals(type)
                        ? OptionalInt.of(429)
                        : openAiTransientStatus(code, type);
            }
            case ANTHROPIC ->
                    switch (type) {
                        case "rate_limit_error" -> OptionalInt.of(429);
                        case "billing_error" -> OptionalInt.of(402);
                        case "overloaded_error" -> OptionalInt.of(529);
                        case "api_error" -> OptionalInt.of(500);
                        case "timeout_error" -> OptionalInt.of(504);
                        case null, default -> OptionalInt.empty();
                    };
            case GEMINI, SYSTEM_ONE -> OptionalInt.empty();
        };
    }

    /**
     * The status of a server-side failure an OpenAI-family error object names by its code or its type,
     * and empty for any other error ({@code spec/v0.3.md} §7).
     */
    private static OptionalInt openAiTransientStatus(@Nullable String code, @Nullable String type) {
        if ("overloaded".equals(code) || "overloaded_error".equals(type)) {
            return OptionalInt.of(529);
        }
        if ("server_is_overloaded".equals(code) || "service_unavailable_error".equals(type)) {
            return OptionalInt.of(503);
        }
        return "server_error".equals(code) || "server_error".equals(type) || "api_error".equals(type)
                ? OptionalInt.of(500)
                : OptionalInt.empty();
    }

    /**
     * The spec's context-overflow rule of OpenAI's dialect, for an error body and a stream's error
     * event. {@code BadRequestError} is vLLM's type for every {@code 400}, {@code
     * invalid_request_error} older llama.cpp's, so there the message decides.
     */
    private static boolean isContextOverflow(
            @Nullable String code, @Nullable String type, String message) {
        if ("context_length_exceeded".equals(code) || "exceed_context_size_error".equals(type)) {
            return true;
        }
        boolean unnamed =
                code == null
                        && (type == null
                                || type.equals("BadRequestError")
                                || type.equals("invalid_request_error"));
        String lower = message.toLowerCase(Locale.ROOT);
        return unnamed && OVERFLOW_PHRASES.stream().anyMatch(lower::contains);
    }

    /** The error of an answer in OpenAI's dialect, on every kind and in every operation of it. */
    static LlmProviderError openAiDialect(HttpEgress.ErrorResponse resp, String model) {
        String raw = new String(resp.body(), StandardCharsets.UTF_8);
        Optional<JsonValue.JsonObject> answer = parseObject(raw);
        // A body that is not a JSON object has no error message to match (spec §7).
        if (answer.isEmpty()) {
            return HttpEgress.classifyGenericStatus(resp, raw);
        }
        JsonValue.JsonObject stated =
                answer.get().getObject("error").orElseGet(JsonValue::emptyObject);
        boolean isOpenRouter = resp.kind() == ProviderKind.OPENROUTER;
        JsonValue.JsonObject error = isOpenRouter ? withProviderMessage(stated) : stated;
        String code = AdapterSupport.nonEmpty(error, "code").orElse(null);
        String type = AdapterSupport.nonEmpty(error, "type").orElse(null);
        String message = error.getString("message").orElse(raw);
        String text = code == null ? message : code + ": " + message;
        if (isOpenRouter) {
            Optional<LlmProviderError> own = openRouter(resp, error, model, text);
            if (own.isPresent()) {
                return own.get();
            }
        }
        if (resp.status() == 400 && isContextOverflow(code, type, message)) {
            return new LlmProviderError.ContextExceeded(model);
        }
        // Not for a refused redirect, whose body says nothing about the call.
        if (resp.status() >= 400 && code != null) {
            if (REFUSED_PROMPT_CODES.contains(code)) {
                return new LlmProviderError.Filtered(SafetyCategory.SAFETY);
            }
            if (!isOpenRouter && AdapterSupport.isOpenAiQuotaCode(code)) {
                return HttpEgress.rateLimited(RateLimitReason.QUOTA, resp.retryAfter(), text);
            }
        }
        LlmProviderError generic = HttpEgress.classifyGenericStatus(resp, text);
        // Without a code the text of an error after a 2xx head names the type (spec §2.6).
        return resp.afterHead()
                        && code == null
                        && type != null
                        && generic instanceof LlmProviderError.Transient(int status, String detail)
                ? new LlmProviderError.Transient(status, type + ": " + detail)
                : generic;
    }

    /**
     * What only OpenRouter says, in the {@code metadata} of its error object; {@code text} is the error's
     * text.
     */
    private static Optional<LlmProviderError> openRouter(
            HttpEgress.ErrorResponse resp, JsonValue.JsonObject error, String model, String text) {
        JsonValue.JsonObject metadata =
                error.getObject("metadata").orElseGet(JsonValue::emptyObject);
        String errorType = metadata.getString("error_type").orElse("");
        if (errorType.equals("context_length_exceeded")) {
            return Optional.of(new LlmProviderError.ContextExceeded(model));
        }
        // The account's other calls hold its budget for now: the credit is not spent (spec §6.2.4).
        if (resp.status() == 402
                && metadata.getString("limit_source")
                        .filter("openrouter_in_flight_budget"::equals)
                        .isPresent()) {
            return Optional.of(
                    HttpEgress.rateLimited(RateLimitReason.RATE, resp.retryAfter(), text));
        }
        if (resp.status() == 403
                && (metadata.optional("reasons").filter(reasons -> !reasons.isNull()).isPresent()
                        || errorType.equals("content_policy_violation")
                        || errorType.equals("refusal"))) {
            return Optional.of(new LlmProviderError.Filtered(SafetyCategory.SAFETY));
        }
        return Optional.empty();
    }

    /**
     * OpenRouter's error with the provider's own message after its own (spec §7, Provider errors), or as
     * it came when it states none.
     */
    static JsonValue.JsonObject withProviderMessage(JsonValue.JsonObject error) {
        Optional<String> message = error.getString("message");
        Optional<String> raw = error.getObject("metadata").flatMap(m -> m.getString("raw"));
        if (message.isEmpty() || raw.isEmpty()) {
            return error;
        }
        Optional<JsonValue.JsonObject> payload = parseObject(raw.get());
        String text =
                payload.flatMap(p -> p.getObject("error"))
                        .flatMap(e -> e.getString("message"))
                        .or(() -> payload.flatMap(p -> p.getString("message")))
                        .orElse(raw.get());
        Map<String, JsonValue> fields = new LinkedHashMap<>(error.fields());
        fields.put("message", JsonValue.of(message.get() + ": " + text));
        return new JsonValue.JsonObject(fields);
    }

    /**
     * The message of an OpenRouter error body: {@code error.message} with the provider's text after it,
     * or the body's own text when it has no {@code error.message} string.
     */
    static String openRouterMessage(byte[] body) {
        String raw = new String(body, StandardCharsets.UTF_8);
        return parseObject(raw)
                .flatMap(answer -> answer.getObject("error"))
                .flatMap(error -> withProviderMessage(error).getString("message"))
                .orElse(raw);
    }

    private static Optional<JsonValue.JsonObject> parseObject(String json) {
        try {
            return JsonCodec.parse(json).asObject();
        } catch (IllegalArgumentException _) {
            return Optional.empty();
        }
    }
}
