package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * An approximate place to search from ({@code spec/v0.3.md} §2.4). At least one part must be set.
 *
 * @param city city
 * @param region region
 * @param country ISO 3166-1 alpha-2 country code
 * @param timezone IANA time zone name
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record UserLocation(
        @Nullable String city,
        @Nullable String region,
        @Nullable String country,
        @Nullable String timezone) {

    private static final String REGION_KEY = "region";
    private static final String COUNTRY_KEY = "country";
    private static final String TIMEZONE_KEY = "timezone";

    private static final Set<String> KNOWN_FIELDS =
            Set.of("city", REGION_KEY, COUNTRY_KEY, TIMEZONE_KEY);

    /**
     * Serializes this location to JSON (omitting absent fields).
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        JsonValue.JsonObject.Builder b = JsonValue.objectBuilder();
        if (city != null) {
            b.put("city", city);
        }
        if (region != null) {
            b.put(REGION_KEY, region);
        }
        if (country != null) {
            b.put(COUNTRY_KEY, country);
        }
        if (timezone != null) {
            b.put(TIMEZONE_KEY, timezone);
        }
        return b.build();
    }

    /**
     * Strictly parses a {@link UserLocation} from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return location
     */
    public static UserLocation fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "UserLocation", KNOWN_FIELDS);
        return new UserLocation(
                fields.optionalString("city"),
                fields.optionalString(REGION_KEY),
                fields.optionalString(COUNTRY_KEY),
                fields.optionalString(TIMEZONE_KEY));
    }
}
