package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
import java.util.Set;

/**
 * The probability of one option of a {@link Question.Choice} ({@code spec/v0.3.md} §7.6).
 *
 * @param name the option's name
 * @param probability its probability, from 0 to 1, as the provider sent it
 */
public record ChoiceProbability(String name, double probability) {
    private static final String PROBABILITY_KEY = "probability";

    private static final Set<String> KNOWN_FIELDS = Set.of("name", PROBABILITY_KEY);

    /** Compact constructor checking the name. */
    public ChoiceProbability {
        Objects.requireNonNull(name, "name");
    }

    JsonValue.JsonObject toJson() {
        return new JsonWriter().put("name", name).put(PROBABILITY_KEY, probability).build();
    }

    static ChoiceProbability fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "ChoiceProbability", KNOWN_FIELDS);
        return new ChoiceProbability(fields.string("name"), fields.number(PROBABILITY_KEY));
    }
}
