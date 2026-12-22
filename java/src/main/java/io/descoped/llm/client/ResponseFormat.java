package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.Objects;
import java.util.Set;

/**
 * Closed structured response format vocabulary ({@code spec/v0.1.md} §2.4).
 */
public sealed interface ResponseFormat permits ResponseFormat.Auto, ResponseFormat.JsonSchema {

    /** Default unconstrained response format. */
    Auto AUTO = new Auto();

    /**
     * Creates a JSON Schema structured output format.
     *
     * @param name schema name
     * @param schema JSON Schema document
     * @return json_schema response format
     */
    static JsonSchema jsonSchema(String name, JsonValue schema) {
        return new JsonSchema(name, schema);
    }

    /**
     * Serializes this response format to JSON.
     *
     * @return JSON object
     */
    default JsonValue.JsonObject toJson() {
        return switch (this) {
            case Auto _ -> JsonValue.objectBuilder().put("kind", "auto").build();
            case JsonSchema(var name, var schema) ->
                    JsonValue.objectBuilder()
                            .put("kind", "json_schema")
                            .put("name", name)
                            .put(JsonSchema.SCHEMA_KEY, schema)
                            .build();
        };
    }

    /**
     * Strictly parses a {@link ResponseFormat} from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return response format
     */
    static ResponseFormat fromJson(JsonValue value) {
        JsonValue.JsonObject obj =
                value.asObject()
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "ResponseFormat must be a JSON object")
                                                .toException());
        String kind =
                obj.getString("kind")
                        .orElseThrow(
                                () ->
                                        new LlmProviderError.Configuration(
                                                        "ResponseFormat missing string field 'kind'")
                                                .toException());
        return switch (kind) {
            case "auto" -> {
                for (String key : obj.fields().keySet()) {
                    if (!key.equals("kind")) {
                        throw new LlmProviderError.Configuration(
                                        "unknown field '" + key + "' in ResponseFormat.auto")
                                .toException();
                    }
                }
                yield AUTO;
            }
            case "json_schema" -> {
                Set<String> allowed = Set.of("kind", "name", JsonSchema.SCHEMA_KEY);
                for (String key : obj.fields().keySet()) {
                    if (!allowed.contains(key)) {
                        throw new LlmProviderError.Configuration(
                                        "unknown field '"
                                                + key
                                                + "' in ResponseFormat.json_schema")
                                .toException();
                    }
                }
                String name =
                        obj.getString("name")
                                .orElseThrow(
                                        () ->
                                                new LlmProviderError.Configuration(
                                                                "ResponseFormat.json_schema missing 'name'")
                                                        .toException());
                JsonValue schema = obj.get(JsonSchema.SCHEMA_KEY);
                if (!(schema instanceof JsonValue.JsonObject)) {
                    throw new LlmProviderError.Configuration(
                                    "ResponseFormat.json_schema.schema must be a JSON object")
                            .toException();
                }
                yield new JsonSchema(name, schema);
            }
            default ->
                    throw new LlmProviderError.Configuration(
                                    "unknown ResponseFormat kind '" + kind + "'")
                            .toException();
        };
    }

    /** Default unconstrained response format. */
    record Auto() implements ResponseFormat {}

    /**
     * Schema-constrained JSON output format.
     *
     * @param name schema name
     * @param schema JSON Schema document
     */
    record JsonSchema(String name, JsonValue schema) implements ResponseFormat {
        private static final String SCHEMA_KEY = "schema";

        /** Compact constructor checking non-null fields. */
        public JsonSchema {
            Objects.requireNonNull(name, "name");
            Objects.requireNonNull(schema, SCHEMA_KEY);
        }
    }
}
