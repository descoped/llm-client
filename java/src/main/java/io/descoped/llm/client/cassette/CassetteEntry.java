package io.descoped.llm.client.cassette;

import io.descoped.llm.client.LlmResponse;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
import java.util.Set;

/**
 * Single recorded request/response exchange in an {@link LlmCassette} ({@code spec/v0.3.md} §6.4).
 *
 * @param requestDigest lowercase hex SHA-256 digest of RFC 8785 JCS canonical request JSON
 * @param response recorded provider response
 */
public record CassetteEntry(String requestDigest, LlmResponse response) {
    private static final String REQUEST_DIGEST_KEY = "request_digest";
    private static final String RESPONSE_KEY = "response";

    private static final Set<String> KNOWN_FIELDS = Set.of(REQUEST_DIGEST_KEY, RESPONSE_KEY);

    /** Compact constructor checking non-null fields. */
    public CassetteEntry {
        Objects.requireNonNull(requestDigest, "requestDigest");
        Objects.requireNonNull(response, RESPONSE_KEY);
    }

    /**
     * Serializes this entry to JSON.
     *
     * @return JSON object
     */
    public JsonValue.JsonObject toJson() {
        return JsonValue.objectBuilder()
                .put(REQUEST_DIGEST_KEY, requestDigest)
                .put(RESPONSE_KEY, response.toJson())
                .build();
    }

    /**
     * Strictly parses a {@link CassetteEntry} from JSON.
     *
     * @param value JSON object
     * @return cassette entry
     */
    public static CassetteEntry fromJson(JsonValue value) {
        JsonValue.JsonObject obj =
                value.asObject()
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "CassetteEntry must be a JSON object")
                                                .toException());
        for (String key : obj.fields().keySet()) {
            if (!KNOWN_FIELDS.contains(key)) {
                throw new LlmProviderError.Configuration(
                                "unknown field '" + key + "' in CassetteEntry")
                        .toException();
            }
        }
        String digest =
                obj.getString(REQUEST_DIGEST_KEY)
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "CassetteEntry missing 'request_digest'")
                                                .toException());
        JsonValue respVal = obj.get(RESPONSE_KEY);
        if (respVal == null || respVal.isNull()) {
            throw new LlmProviderError.Configuration("CassetteEntry missing 'response'")
                    .toException();
        }
        return new CassetteEntry(digest, LlmResponse.fromJson(respVal));
    }
}
