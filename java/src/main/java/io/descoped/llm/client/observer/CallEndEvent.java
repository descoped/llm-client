package io.descoped.llm.client.observer;

import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.TokenUsage;
import io.descoped.llm.client.error.UpstreamTimeoutPhase;
import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
import org.jspecify.annotations.Nullable;

/**
 * One finished call ({@code spec/v0.3.md} §6.5), reported exactly once and after all of its
 * attempt events. The finish reason is not repeated here: the caller has it in the response.
 *
 * @param callId the call's number within its provider instance, from 1
 * @param operation the operation
 * @param provider the profile id
 * @param providerKind the provider kind
 * @param model the request's model, or {@code null} for {@code list_models}
 * @param outcome how the call ended
 * @param durationMs milliseconds of the whole call
 * @param attempts HTTP attempts made; 0 when the call was refused before any network call
 * @param ttftMs streaming only: milliseconds from the start of the call to the first output chunk,
 *     or {@code null} when none arrived
 * @param usage the latest usage the provider stated in the call's {@code 2xx} answer, whatever the
 *     outcome, for {@code embed} its input tokens; {@code null} for {@code list_models}, and when the
 *     provider stated none. The counts of a stream that did not end can be lower than those the
 *     provider bills
 * @param audioSeconds {@code transcribe} only: the length of the recording, or {@code null} when the
 *     provider does not report it
 * @param errorKind the closed {@code LlmProviderError} kind when {@code outcome} is
 *     {@link CallOutcome#ERROR}, else {@code null}
 * @param timeoutPhase the phase of an {@code upstream_timeout} error, else {@code null}
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record CallEndEvent(
        long callId,
        Operation operation,
        String provider,
        ProviderKind providerKind,
        @Nullable String model,
        CallOutcome outcome,
        long durationMs,
        int attempts,
        @Nullable Long ttftMs,
        @Nullable TokenUsage usage,
        @Nullable Double audioSeconds,
        @Nullable String errorKind,
        @Nullable UpstreamTimeoutPhase timeoutPhase) {

    /** Compact constructor validating required components. */
    public CallEndEvent {
        Objects.requireNonNull(operation, "operation");
        Objects.requireNonNull(provider, "provider");
        Objects.requireNonNull(providerKind, "providerKind");
        Objects.requireNonNull(outcome, "outcome");
    }

    /**
     * Returns the normative JSON projection (snake_case; absent fields omitted).
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        JsonValue.JsonObject.Builder b =
                JsonValue.objectBuilder()
                        .put("call_id", callId)
                        .put("operation", operation.wireValue())
                        .put("provider", provider)
                        .put("provider_kind", providerKind.wireValue());
        if (model != null) {
            b.put("model", model);
        }
        b.put("outcome", outcome.wireValue())
                .put("duration_ms", durationMs)
                .put("attempts", attempts);
        if (ttftMs != null) {
            b.put("ttft_ms", ttftMs);
        }
        if (usage != null) {
            b.put("usage", usage.toJson());
        }
        if (audioSeconds != null) {
            b.put("audio_seconds", audioSeconds);
        }
        if (errorKind != null) {
            b.put("error_kind", errorKind);
        }
        if (timeoutPhase != null) {
            b.put("timeout_phase", timeoutPhase.wireValue());
        }
        return b.build();
    }
}
