package io.descoped.llm.client.json;

import io.descoped.llm.client.ProviderCredential;
import io.descoped.llm.client.internal.json.JacksonBridge;
import java.util.Objects;

/**
 * JSON parsing and serialization facade backed internally by Jackson without exposing Jackson types
 * in the public API.
 */
public final class JsonCodec {
    private JsonCodec() {}

    /**
     * Parses JSON text into a {@link JsonValue}.
     *
     * @param json UTF-8 JSON string
     * @return parsed JSON value
     * @throws IllegalArgumentException if the input is not valid JSON or writes a lone surrogate as an
     *     escape
     */
    public static JsonValue parse(String json) {
        Objects.requireNonNull(json, "json");
        return JacksonBridge.parse(json);
    }

    /**
     * Parses UTF-8 JSON bytes into a {@link JsonValue}.
     *
     * @param bytes UTF-8 JSON bytes
     * @return parsed JSON value
     * @throws IllegalArgumentException if the input is not valid JSON, is not UTF-8, starts with a byte
     *     order mark or writes a lone surrogate as an escape
     */
    public static JsonValue parse(byte[] bytes) {
        Objects.requireNonNull(bytes, "bytes");
        return JacksonBridge.parse(bytes);
    }

    /**
     * Serializes a {@link JsonValue} to compact JSON text.
     *
     * @param value JSON value
     * @return compact JSON string
     * @throws IllegalArgumentException if the value is nested too deeply to write
     */
    public static String stringify(JsonValue value) {
        Objects.requireNonNull(value, "value");
        return JacksonBridge.stringify(value);
    }

    /**
     * Serializes a {@link JsonValue} to pretty-printed JSON text.
     *
     * @param value JSON value
     * @return pretty-printed JSON string
     * @throws IllegalArgumentException if the value is nested too deeply to write
     */
    public static String stringifyPretty(JsonValue value) {
        Objects.requireNonNull(value, "value");
        return JacksonBridge.stringifyPretty(value);
    }

    /**
     * Refuses serialization of {@link ProviderCredential} fail-closed so secret material can never
     * be emitted as JSON.
     *
     * @param credential credential whose serialization is refused
     * @return never returns normally
     * @throws UnsupportedOperationException always thrown to prevent secret leakage
     */
    public static String stringify(ProviderCredential credential) {
        Objects.requireNonNull(credential, "credential");
        throw new UnsupportedOperationException(
                "Refusing to serialize ProviderCredential (" + credential.redactedString() + ")");
    }
}
