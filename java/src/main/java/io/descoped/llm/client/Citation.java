package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * One source of a {@link ContentBlock.Text} block in a response ({@code spec/v0.1.md} §2.4).
 *
 * <p>{@code start} and {@code end} count Unicode code points of the block's text; {@link
 * String#offsetByCodePoints} turns one into an index of the string.
 *
 * @param url address of the source
 * @param title title of the source
 * @param citedText text of the source
 * @param start first code point of the block's text that the source belongs to; {@code null} when
 *     the provider names no part of it
 * @param end end of that part, exclusive; {@code null} when {@code start} is
 * @param encrypted Anthropic's opaque reference to the source, sent back with the block
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record Citation(
        String url,
        @Nullable String title,
        @Nullable String citedText,
        @Nullable Long start,
        @Nullable Long end,
        @Nullable String encrypted) {

    private static final Set<String> KNOWN_FIELDS =
            Set.of("url", "title", "cited_text", "start", "end", "encrypted");

    /** Compact constructor checking non-null url. */
    public Citation {
        Objects.requireNonNull(url, "url");
    }

    /**
     * Serializes this citation to JSON (omitting absent fields).
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        JsonValue.JsonObject.Builder b = JsonValue.objectBuilder().put("url", url);
        if (title != null) {
            b.put("title", title);
        }
        if (citedText != null) {
            b.put("cited_text", citedText);
        }
        if (start != null) {
            b.put("start", start.longValue());
        }
        if (end != null) {
            b.put("end", end.longValue());
        }
        if (encrypted != null) {
            b.put("encrypted", encrypted);
        }
        return b.build();
    }

    /**
     * Strictly parses a {@link Citation} from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return citation
     */
    public static Citation fromJson(JsonValue value) {
        JsonFields fields = JsonFields.of(value, "Citation", KNOWN_FIELDS);
        return new Citation(
                fields.string("url"),
                fields.optionalString("title"),
                fields.optionalString("cited_text"),
                fields.optionalCount("start", Long.MAX_VALUE),
                fields.optionalCount("end", Long.MAX_VALUE),
                fields.optionalString("encrypted"));
    }
}
