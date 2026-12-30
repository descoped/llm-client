package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * An option of a {@link Question.Choice} ({@code spec/v0.3.md} §7.6).
 *
 * @param name the option's name, the one its answer comes back under
 * @param description optional words on what the option means
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record ChoiceOption(String name, @Nullable String description) {
    private static final String DESCRIPTION_KEY = "description";

    private static final Set<String> KNOWN_FIELDS = Set.of("name", DESCRIPTION_KEY);

    /** Compact constructor checking the name. */
    public ChoiceOption {
        Objects.requireNonNull(name, "name");
    }

    /**
     * Creates an option without a description.
     *
     * @param name the option's name
     * @return the option
     */
    public static ChoiceOption of(String name) {
        return new ChoiceOption(name, null);
    }

    /**
     * Returns this option with a description.
     *
     * @param description what the option means
     * @return the new option
     */
    public ChoiceOption withDescription(String description) {
        return new ChoiceOption(name, Objects.requireNonNull(description, DESCRIPTION_KEY));
    }

    JsonValue.JsonObject toJson() {
        return new JsonWriter().put("name", name).put(DESCRIPTION_KEY, description).build();
    }

    static ChoiceOption fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "ChoiceOption", KNOWN_FIELDS);
        return new ChoiceOption(fields.string("name"), fields.optionalString(DESCRIPTION_KEY));
    }
}
