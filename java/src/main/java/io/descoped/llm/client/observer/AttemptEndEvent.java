package io.descoped.llm.client.observer;

import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.json.JsonValue;
import java.util.Map;
import java.util.Objects;
import org.jspecify.annotations.Nullable;

/**
 * One finished HTTP attempt ({@code spec/v0.1.md} §6.5). Carries closed data only: never a body, a
 * URL, a credential or a header outside the §6.3 allowlist.
 *
 * @param callId the call's number within its provider instance, from 1
 * @param operation the operation the attempt belongs to
 * @param provider the profile {@code id}
 * @param providerKind the provider's wire kind
 * @param model the requested model, or {@code null} for {@code list_models}
 * @param attempt the attempt's number within its call, from 1
 * @param httpStatus the response status, or {@code null} when no response head arrived
 * @param durationMs milliseconds from sending the request to the response head or the failure
 * @param safeHeaders the §6.3 safe headers of the response; empty when there was no response
 * @param retry the wait that follows, or {@code null} unless the retry policy decided to retry
 *     this attempt ({@code spec/v0.1.md} §6.2)
 * @param queuedMs milliseconds this attempt waited for admission in {@code Limiter.acquire}, or
 *     {@code null} when no limiter is set ({@code spec/v0.1.md} §6.2.5)
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record AttemptEndEvent(
        long callId,
        Operation operation,
        String provider,
        ProviderKind providerKind,
        @Nullable String model,
        int attempt,
        @Nullable Integer httpStatus,
        long durationMs,
        Map<String, String> safeHeaders,
        @Nullable RetryWait retry,
        @Nullable Long queuedMs) {

    /** Compact constructor validating and defensively copying. */
    public AttemptEndEvent {
        Objects.requireNonNull(operation, "operation");
        Objects.requireNonNull(provider, "provider");
        Objects.requireNonNull(providerKind, "providerKind");
        safeHeaders = Map.copyOf(Objects.requireNonNull(safeHeaders, "safeHeaders"));
    }

    /**
     * Returns the normative JSON projection (snake_case; absent fields omitted).
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        JsonValue.JsonObject.Builder headers = JsonValue.objectBuilder();
        safeHeaders.entrySet().stream()
                .sorted(Map.Entry.comparingByKey())
                .forEach(e -> headers.put(e.getKey(), e.getValue()));
        JsonValue.JsonObject.Builder b =
                JsonValue.objectBuilder()
                        .put("call_id", callId)
                        .put("operation", operation.wireValue())
                        .put("provider", provider)
                        .put("provider_kind", providerKind.wireValue());
        if (model != null) {
            b.put("model", model);
        }
        b.put("attempt", (long) attempt);
        if (httpStatus != null) {
            b.put("http_status", (long) httpStatus);
        }
        b.put("duration_ms", durationMs).put("safe_headers", headers.build());
        if (retry != null) {
            b.put("retry", retry.toJson());
        }
        if (queuedMs != null) {
            b.put("queued_ms", queuedMs);
        }
        return b.build();
    }
}
