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
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * Errors as the vendors state them ({@code spec/v0.3.md} §7): the errors of OpenAI's dialect, and the
 * error object of any kind after a {@code 2xx} head.
 */
final class VendorErrors {
    private static final String ERROR_KEY = "error";
    private static final String MESSAGE_KEY = "message";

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
        Optional<JsonValue.JsonObject> error = answer.getObject(ERROR_KEY);
        if (error.isPresent()) {
            throw afterHead(kind, error.get(), classify).toException();
        }
    }

    /**
     * The error of an error object after a {@code 2xx} head: that of an answer with this body and the
     * status the object gives or is read by, without a delay hint.
     */
    static LlmProviderError afterHead(
            ProviderKind kind, JsonValue.JsonObject stated, HttpEgress.ErrorClassifier classify) {
        Map<String, JsonValue> fields = new LinkedHashMap<>(stated.fields());
        boolean hasMessage = stated.getString(MESSAGE_KEY).isPresent();
        if (!hasMessage) {
            fields.put(MESSAGE_KEY, JsonValue.of(NO_ERROR_MESSAGE));
        }
        JsonValue.JsonObject error = new JsonValue.JsonObject(fields);
        // Any other number counts as absent.
        StatusOf status =
                error.getLong("code")
                        .filter(code -> code >= 400 && code <= 599)
                        .<StatusOf>map(code -> new StatusOf.Known(code.intValue()))
                        .orElseGet(() -> namedStatus(kind, error));
        JsonValue body = JsonValue.objectBuilder().put(ERROR_KEY, error).build();
        LlmProviderError classified =
                classify.classify(
                        new HttpEgress.ErrorResponse(
                                status.number(),
                                NO_HEADERS,
                                JsonCodec.stringify(body).getBytes(StandardCharsets.UTF_8),
                                null,
                                kind,
                                true));
        // Without a message the provider sent no text.
        if (!hasMessage && classified instanceof LlmProviderError.RateLimited(var reason, var hint, _)) {
            return new LlmProviderError.RateLimited(reason, hint);
        }
        return switch (status) {
            case StatusOf.Known _ -> classified;
            case StatusOf.ReadAs _ -> withoutStatus(classified);
        };
    }

    /** The error without the status that the provider did not state (spec §2.6). */
    private static LlmProviderError withoutStatus(LlmProviderError error) {
        if (error instanceof LlmProviderError.Status(_, var message)) {
            return new LlmProviderError.Status(null, message);
        }
        if (error instanceof LlmProviderError.Transient(_, var detail)) {
            return new LlmProviderError.Transient(null, detail);
        }
        return error;
    }

    /** The status of an error object after a {@code 2xx} head ({@code spec/v0.3.md} §7). */
    private sealed interface StatusOf {
        int number();

        /** The object states it, or names an error whose status the provider documents. */
        record Known(int number) implements StatusOf {}

        /** The provider states none: the object is read by the rules of this one. */
        record ReadAs(int number) implements StatusOf {}
    }

    /**
     * The status that the {@code code} or the {@code type} of an error object names, or the one by whose
     * rules the object is read.
     */
    private static StatusOf namedStatus(ProviderKind kind, JsonValue.JsonObject error) {
        String code = AdapterSupport.nonEmpty(error, "code").orElse(null);
        String type = AdapterSupport.nonEmpty(error, "type").orElse(null);
        return switch (kind) {
            case OPENAI, OPENAI_COMPATIBLE, OPENROUTER -> {
                if (isContextOverflow(code, type, error.getString(MESSAGE_KEY).orElse(""))) {
                    yield new StatusOf.ReadAs(400);
                }
                if ("rate_limit_exceeded".equals(code)
                        || "slow_down".equals(code)
                        || "flex_unavailable".equals(code)
                        || "rate_limit_error".equals(type)) {
                    yield new StatusOf.Known(429);
                }
                if ("server_is_overloaded".equals(code) || "service_unavailable_error".equals(type)) {
                    yield new StatusOf.Known(503);
                }
                yield new StatusOf.ReadAs(isServerFailure(code, type) ? 500 : 400);
            }
            // The statuses that Anthropic documents for the types that are not a mistake in the request.
            case ANTHROPIC ->
                    switch (type) {
                        case "authentication_error" -> new StatusOf.Known(401);
                        case "billing_error" -> new StatusOf.Known(402);
                        case "permission_error" -> new StatusOf.Known(403);
                        case "not_found_error" -> new StatusOf.Known(404);
                        case "conflict_error" -> new StatusOf.Known(409);
                        case "request_too_large" -> new StatusOf.Known(413);
                        case "rate_limit_error" -> new StatusOf.Known(429);
                        case "overloaded_error" -> new StatusOf.Known(529);
                        case "api_error" -> new StatusOf.Known(500);
                        // Anthropic sends it with several statuses.
                        case "timeout_error" -> new StatusOf.ReadAs(504);
                        case null, default -> new StatusOf.ReadAs(400);
                    };
            case GEMINI, SYSTEM_ONE -> new StatusOf.ReadAs(400);
        };
    }

    /**
     * Whether an error object of OpenAI's dialect names a failure of the server that has no documented
     * status ({@code spec/v0.3.md} §7).
     */
    private static boolean isServerFailure(@Nullable String code, @Nullable String type) {
        return "overloaded".equals(code)
                || "server_error".equals(code)
                || "overloaded_error".equals(type)
                || "server_error".equals(type)
                || "api_error".equals(type);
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
                answer.get().getObject(ERROR_KEY).orElseGet(JsonValue::emptyObject);
        boolean isOpenRouter = resp.kind() == ProviderKind.OPENROUTER;
        JsonValue.JsonObject error = isOpenRouter ? withProviderMessage(stated) : stated;
        String code = AdapterSupport.nonEmpty(error, "code").orElse(null);
        String type = AdapterSupport.nonEmpty(error, "type").orElse(null);
        String message = error.getString(MESSAGE_KEY).orElse(raw);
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
        Optional<LlmProviderError> named = namedByCode(resp, code, text);
        if (named.isPresent()) {
            return named.get();
        }
        LlmProviderError generic = HttpEgress.classifyGenericStatus(resp, text);
        // Without a code the text of an error after a 2xx head names the type (spec §2.6).
        return resp.afterHead()
                        && code == null
                        && type != null
                        && generic instanceof LlmProviderError.Transient(var status, var detail)
                ? new LlmProviderError.Transient(status, type + ": " + detail)
                : generic;
    }

    /** The error that the {@code code} names by itself: a refused prompt, or a quota that is used up. */
    private static Optional<LlmProviderError> namedByCode(
            HttpEgress.ErrorResponse resp, @Nullable String code, String text) {
        // Not for a refused redirect, whose body says nothing about the call.
        if (code == null || resp.status() < 400) {
            return Optional.empty();
        }
        if (REFUSED_PROMPT_CODES.contains(code)) {
            return Optional.of(new LlmProviderError.Filtered(SafetyCategory.SAFETY));
        }
        if (resp.kind() != ProviderKind.OPENROUTER && AdapterSupport.isOpenAiQuotaCode(code)) {
            return Optional.of(
                    HttpEgress.rateLimited(RateLimitReason.QUOTA, resp.retryAfter(), text));
        }
        return Optional.empty();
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
        Optional<String> message = error.getString(MESSAGE_KEY);
        Optional<String> raw = error.getObject("metadata").flatMap(m -> m.getString("raw"));
        if (message.isEmpty() || raw.isEmpty()) {
            return error;
        }
        Optional<JsonValue.JsonObject> payload = parseObject(raw.get());
        String text =
                payload.flatMap(p -> p.getObject(ERROR_KEY))
                        .flatMap(e -> e.getString(MESSAGE_KEY))
                        .or(() -> payload.flatMap(p -> p.getString(MESSAGE_KEY)))
                        .orElse(raw.get());
        Map<String, JsonValue> fields = new LinkedHashMap<>(error.fields());
        fields.put(MESSAGE_KEY, JsonValue.of(message.get() + ": " + text));
        return new JsonValue.JsonObject(fields);
    }

    /**
     * The message of an OpenRouter error body: {@code error.message} with the provider's text after it,
     * or the body's own text when it has no {@code error.message} string.
     */
    static String openRouterMessage(byte[] body) {
        String raw = new String(body, StandardCharsets.UTF_8);
        return parseObject(raw)
                .flatMap(answer -> answer.getObject(ERROR_KEY))
                .flatMap(error -> withProviderMessage(error).getString(MESSAGE_KEY))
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
