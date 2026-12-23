package io.descoped.llm.client;

import java.util.Objects;

/**
 * The probability of one option of a {@link Question.Choice} ({@code spec/v0.3.md} §7.6).
 *
 * @param name the option's name
 * @param probability its probability, from 0 to 1, as the provider sent it
 */
public record ChoiceProbability(String name, double probability) {
    /** Compact constructor checking the name. */
    public ChoiceProbability {
        Objects.requireNonNull(name, "name");
    }
}
