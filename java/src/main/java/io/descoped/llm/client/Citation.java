package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * One source of a {@link ContentBlock.Text} block in a response ({@code spec/v0.3.md} §2.4).
 *
 * <p>{@code start} and {@code end} count Unicode code points of the block's text; {@link
 * String#offsetByCodePoints} turns one into an index of the string.
 *
 * @param url address of the source
 * @param fileId the provider's id of the file that is the source, or of a file the model made
 * @param containerId the container that holds the file, when it is there
 * @param title title of the source
 * @param citedText text of the source
 * @param page page of the source, as the provider counts it
 * @param start first code point of the block's text that the source belongs to; {@code null} when
 *     the provider names no part of it
 * @param end end of that part, exclusive; {@code null} when {@code start} is
 * @param encrypted Anthropic's opaque reference to the source, sent back with the block
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public record Citation(
        @Nullable String url,
        @Nullable String fileId,
        @Nullable String containerId,
        @Nullable String title,
        @Nullable String citedText,
        @Nullable Long page,
        @Nullable Long start,
        @Nullable Long end,
        @Nullable String encrypted) {

    private static final String FILE_ID_KEY = "file_id";
    private static final String CONTAINER_ID_KEY = "container_id";
    private static final String TITLE_KEY = "title";
    private static final String CITED_TEXT_KEY = "cited_text";
    private static final String START_KEY = "start";
    private static final String ENCRYPTED_KEY = "encrypted";

    private static final Set<String> KNOWN_FIELDS =
            Set.of(
                    "url",
                    FILE_ID_KEY,
                    CONTAINER_ID_KEY,
                    TITLE_KEY,
                    CITED_TEXT_KEY,
                    "page",
                    START_KEY,
                    "end",
                    ENCRYPTED_KEY);

    /**
     * Serializes this citation to JSON (omitting absent fields).
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        JsonValue.JsonObject.Builder b = JsonValue.objectBuilder();
        if (url != null) {
            b.put("url", url);
        }
        if (fileId != null) {
            b.put(FILE_ID_KEY, fileId);
        }
        if (containerId != null) {
            b.put(CONTAINER_ID_KEY, containerId);
        }
        if (title != null) {
            b.put(TITLE_KEY, title);
        }
        if (citedText != null) {
            b.put(CITED_TEXT_KEY, citedText);
        }
        if (page != null) {
            b.put("page", page.longValue());
        }
        if (start != null) {
            b.put(START_KEY, start.longValue());
        }
        if (end != null) {
            b.put("end", end.longValue());
        }
        if (encrypted != null) {
            b.put(ENCRYPTED_KEY, encrypted);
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
                fields.optionalString("url"),
                fields.optionalString(FILE_ID_KEY),
                fields.optionalString(CONTAINER_ID_KEY),
                fields.optionalString(TITLE_KEY),
                fields.optionalString(CITED_TEXT_KEY),
                fields.optionalCount("page", Long.MAX_VALUE),
                fields.optionalCount(START_KEY, Long.MAX_VALUE),
                fields.optionalCount("end", Long.MAX_VALUE),
                fields.optionalString(ENCRYPTED_KEY));
    }
}
