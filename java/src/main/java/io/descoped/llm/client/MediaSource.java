package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
import java.util.Set;

/**
 * Where the bytes of a {@link ContentBlock.Image}, a {@link ContentBlock.Document} or a {@link
 * StatePart.Image} come from ({@code spec/v0.1.md} §2.4).
 */
public sealed interface MediaSource permits MediaSource.Base64, MediaSource.Url {

    /**
     * Creates a source from the bytes themselves.
     *
     * @param mediaType IANA media type, such as {@code image/png}
     * @param data the bytes in standard base64 with padding
     * @return base64 source
     */
    static Base64 base64(String mediaType, String data) {
        return new Base64(mediaType, data);
    }

    /**
     * Creates a source from a public address.
     *
     * @param url address the provider fetches
     * @return URL source
     */
    static Url url(String url) {
        return new Url(url);
    }

    /**
     * Serializes this source to its canonical {@link JsonValue.JsonObject} representation.
     *
     * @return JSON object
     */
    default JsonValue.JsonObject toJson() {
        return switch (this) {
            case Base64(var mediaType, var data) ->
                    JsonValue.objectBuilder()
                            .put("kind", "base64")
                            .put("media_type", mediaType)
                            .put("data", data)
                            .build();
            case Url(var url) ->
                    JsonValue.objectBuilder().put("kind", "url").put("url", url).build();
        };
    }

    /**
     * Strictly parses a {@link MediaSource} from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return media source
     */
    static MediaSource fromJson(JsonValue value) {
        JsonValue.JsonObject obj =
                value.asObject().orElseThrow(() -> refused("MediaSource must be a JSON object"));
        String kind = required(obj, "kind");
        return switch (kind) {
            case "base64" -> {
                rejectUnknownFields(obj, Set.of("kind", "media_type", "data"));
                yield new Base64(required(obj, "media_type"), required(obj, "data"));
            }
            case "url" -> {
                rejectUnknownFields(obj, Set.of("kind", "url"));
                yield new Url(required(obj, "url"));
            }
            default -> throw refused("unknown MediaSource kind '" + kind + "'");
        };
    }

    private static String required(JsonValue.JsonObject obj, String field) {
        return obj.getString(field)
                .orElseThrow(() -> refused("MediaSource missing string field '" + field + "'"));
    }

    private static void rejectUnknownFields(JsonValue.JsonObject obj, Set<String> allowed) {
        for (String key : obj.fields().keySet()) {
            if (!allowed.contains(key)) {
                throw refused("unknown field '" + key + "' in MediaSource");
            }
        }
    }

    private static RuntimeException refused(String message) {
        return new LlmProviderError.Configuration(message).toException();
    }

    /**
     * The bytes themselves.
     *
     * @param mediaType IANA media type, such as {@code image/png}
     * @param data the bytes in standard base64 with padding (RFC 4648 §4)
     */
    record Base64(String mediaType, String data) implements MediaSource {
        /** Compact constructor checking required fields. */
        public Base64 {
            Objects.requireNonNull(mediaType, "mediaType");
            Objects.requireNonNull(data, "data");
        }
    }

    /**
     * A public address the provider fetches; the library never fetches it.
     *
     * @param url the address
     */
    record Url(String url) implements MediaSource {
        /** Compact constructor checking non-null url. */
        public Url {
            Objects.requireNonNull(url, "url");
        }
    }
}
