package io.descoped.llm.client.limiter;

import java.util.List;
import java.util.Objects;

/**
 * What a {@link AimdCore#release}, {@link AimdCore#advance} or {@link AimdCore#withdraw} decided for
 * waiting attempts, in the order it happened ({@code spec/v0.1.md} §6.2.6).
 *
 * @param admitted the ids admitted
 * @param refused the ids refused
 */
public record Step(List<Long> admitted, List<Refusal> refused) {

    /** Compact constructor defensively copying. */
    public Step {
        admitted = List.copyOf(Objects.requireNonNull(admitted, "admitted"));
        refused = List.copyOf(Objects.requireNonNull(refused, "refused"));
    }
}
