package io.descoped.llm.client;

import io.descoped.llm.client.json.JsonValue;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * One source of a {@link ContentBlock.Text} block in a response ({@code spec/v0.1.md} §2.4).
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

    private static final String FILE_ID = "file_id";
    private static final String CONTAINER_ID = "container_id";
    private static final String TITLE = "title";
    private static final String CITED_TEXT = "cited_text";
    private static final String START = "start";
    private static final String ENCRYPTED = "encrypted";

    private static final Set<String> KNOWN_FIELDS =
            Set.of(
                    "url",
                    FILE_ID,
                    CONTAINER_ID,
                    TITLE,
                    CITED_TEXT,
                    "page",
                    START,
                    "end",
                    ENCRYPTED);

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
            b.put(FILE_ID, fileId);
        }
        if (containerId != null) {
            b.put(CONTAINER_ID, containerId);
        }
        if (title != null) {
            b.put(TITLE, title);
        }
        if (citedText != null) {
            b.put(CITED_TEXT, citedText);
        }
        if (page != null) {
            b.put("page", page.longValue());
        }
        if (start != null) {
            b.put(START, start.longValue());
        }
        if (end != null) {
            b.put("end", end.longValue());
        }
        if (encrypted != null) {
            b.put(ENCRYPTED, encrypted);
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
                fields.optionalString(FILE_ID),
                fields.optionalString(CONTAINER_ID),
                fields.optionalString(TITLE),
                fields.optionalString(CITED_TEXT),
                fields.optionalCount("page", Long.MAX_VALUE),
                fields.optionalCount(START, Long.MAX_VALUE),
                fields.optionalCount("end", Long.MAX_VALUE),
                fields.optionalString(ENCRYPTED));
    }
}
