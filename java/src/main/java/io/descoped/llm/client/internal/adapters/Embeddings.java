package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.EmbeddingRequest;
import io.descoped.llm.client.EmbeddingResponse;
import io.descoped.llm.client.EmbeddingUsage;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.internal.egress.HttpEgress;
import io.descoped.llm.client.internal.json.JacksonBridge;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.Base64;
import java.util.List;
import java.util.Locale;
import java.util.Optional;
import java.util.stream.StreamSupport;
import org.jspecify.annotations.Nullable;
import tools.jackson.databind.JsonNode;

/**
 * What the embedders share ({@code spec/v0.1.md} §7.2): the request bodies, the refusal of a text
 * that is too long, and the vectors of the answer.
 */
final class Embeddings {
    private Embeddings() {}

    /**
     * The body of OpenAI's dialect.
     *
     * @param preferences OpenRouter's {@code provider} object, or {@code null}
     */
    static JsonValue.JsonObject openAiBody(
            EmbeddingRequest request, String encodingFormat, @Nullable JsonValue preferences) {
        JsonValue.JsonObject.Builder body =
                JsonValue.objectBuilder()
                        .put("model", request.model())
                        .put(
                                "input",
                                JsonValue.array(
                                        request.inputs().stream()
                                                .<JsonValue>map(JsonValue::of)
                                                .toList()))
                        .put("encoding_format", encodingFormat);
        if (request.dimensions() != null) {
            body.put("dimensions", request.dimensions().longValue());
        }
        if (request.inputType() != null) {
            body.put("input_type", request.inputType());
        }
        if (preferences != null) {
            body.put("provider", preferences);
        }
        return ProviderOptions.addTo(body.build(), request.providerOptions());
    }

    /** One entry per text: several texts as parts of one {@code content} come back as one vector. */
    static JsonValue.JsonObject geminiBody(EmbeddingRequest request) {
        List<JsonValue> requests =
                request.inputs().stream().map(text -> geminiEntry(request, text)).toList();
        return JsonValue.objectBuilder().put("requests", JsonValue.array(requests)).build();
    }

    private static JsonValue geminiEntry(EmbeddingRequest request, String text) {
        JsonValue part = JsonValue.objectBuilder().put("text", text).build();
        JsonValue.JsonObject.Builder entry =
                JsonValue.objectBuilder()
                        .put("model", "models/" + request.model())
                        .put(
                                "content",
                                JsonValue.objectBuilder()
                                        .put("parts", JsonValue.array(part))
                                        .build())
                        .put(
                                "embedContentConfig",
                                JsonValue.objectBuilder().put("autoTruncate", false).build());
        // Marked deprecated by Google, but the only place that every embedding model reads.
        if (request.inputType() != null) {
            entry.put("taskType", request.inputType());
        }
        if (request.dimensions() != null) {
            entry.put("outputDimensionality", request.dimensions().longValue());
        }
        return ProviderOptions.addTo(entry.build(), request.providerOptions());
    }

    /**
     * A text too long for the model, refused in OpenAI's dialect. {@code type} is absent (OpenRouter)
     * or names only a bad request, and {@code code} is absent or the number of the status
     * (OpenRouter), so the message decides.
     */
    static Optional<LlmProviderError> openAiTextTooLong(
            HttpEgress.ErrorResponse resp, String model) {
        return errorObject(resp)
                .filter(error -> named(error, "code").isEmpty())
                .filter(
                        error ->
                                named(error, "type")
                                        .map("invalid_request_error"::equals)
                                        .orElse(true))
                .flatMap(error -> error.getString("message"))
                .map(message -> message.toLowerCase(Locale.ROOT))
                .filter(
                        message ->
                                message.contains("maximum input length")
                                        || message.contains("maximum context length"))
                .map(_ -> LlmProviderError.ContextExceeded.of(model));
    }

    /** A text too long for a Gemini model that was told not to cut it. */
    static Optional<LlmProviderError> geminiTextTooLong(
            HttpEgress.ErrorResponse resp, String model) {
        return errorObject(resp)
                .filter(error -> error.getString("status").equals(Optional.of("INVALID_ARGUMENT")))
                .flatMap(error -> error.getString("message"))
                .map(message -> message.toLowerCase(Locale.ROOT))
                .filter(message -> message.contains("exceeds the maximum number of tokens"))
                .map(_ -> LlmProviderError.ContextExceeded.of(model));
    }

    private static Optional<String> named(JsonValue.JsonObject error, String key) {
        return error.getString(key).filter(name -> !name.isEmpty());
    }

    /** The error object of a {@code 400}, if its body has one. */
    private static Optional<JsonValue.JsonObject> errorObject(HttpEgress.ErrorResponse resp) {
        if (resp.status() != 400) {
            return Optional.empty();
        }
        try {
            return JsonCodec.parse(resp.body()).asObject().flatMap(o -> o.getObject("error"));
        } catch (IllegalArgumentException _) {
            return Optional.empty();
        }
    }

    /** The answer, with its list of vectors kept apart. */
    static JacksonBridge.Apart readAnswer(byte[] body, String listKey) {
        try {
            return JacksonBridge.parseApart(body, listKey);
        } catch (IllegalArgumentException ex) {
            throw malformed("invalid embeddings JSON: " + ex.getMessage());
        }
    }

    static EmbeddingResponse parseGemini(byte[] body, EmbeddingRequest request) {
        JacksonBridge.Apart answer = readAnswer(body, "embeddings");
        return new EmbeddingResponse(
                vectorsInOrder(answer.taken(), "values", request),
                null,
                usage(answer.rest(), "usageMetadata", "promptTokenCount"),
                null);
    }

    /** The usage of a response, or {@code null} when the provider reports no count. */
    static @Nullable EmbeddingUsage usage(
            JsonValue.JsonObject answer, String usageKey, String countKey) {
        return answer.getObject(usageKey)
                .flatMap(counts -> AdapterSupport.tokenCount(counts, countKey))
                .map(EmbeddingUsage::new)
                .orElse(null);
    }

    /**
     * The vectors in the order of the texts, or {@code parse}: a wrong vector cannot be told from a
     * right one.
     */
    static List<float[]> vectorsInOrder(
            @Nullable JsonNode list, String vectorKey, EmbeddingRequest request) {
        if (list == null || !list.isArray()) {
            throw malformed("the embeddings answer has no list of vectors");
        }
        int count = request.inputs().size();
        if (list.size() != count) {
            throw malformed(list.size() + " vectors for " + count + " texts");
        }
        boolean indexed =
                StreamSupport.stream(list.spliterator(), false)
                        .anyMatch(entry -> entry.hasNonNull("index"));
        float[][] ordered = new float[count][];
        int position = 0;
        for (JsonNode entry : list) {
            if (!entry.isObject()) {
                throw malformed("an entry of the embeddings answer is not an object");
            }
            int place = indexed ? indexOf(entry) : position;
            if (place < 0 || place >= count || ordered[place] != null) {
                throw malformed("the index values of the vectors are not one for each text");
            }
            ordered[place] = readVector(entry.get(vectorKey));
            position++;
        }
        requireOneLength(ordered, request.dimensions());
        return List.of(ordered);
    }

    /** Every vector has the length asked for, or, with none asked, the same length as the first. */
    private static void requireOneLength(float[][] vectors, @Nullable Integer asked) {
        int length = asked == null ? vectors[0].length : asked;
        if (length == 0 || Arrays.stream(vectors).anyMatch(vector -> vector.length != length)) {
            throw malformed(
                    asked == null
                            ? "the vectors are empty or of unequal length"
                            : "a vector does not have the " + asked + " dimensions asked for");
        }
    }

    /** The entry's index, or -1 when it is none. */
    private static int indexOf(JsonNode entry) {
        JsonNode index = entry.get("index");
        return index != null && index.isIntegralNumber() && index.canConvertToInt()
                ? index.intValue()
                : -1;
    }

    /** One vector: a list of numbers, or base64 of little-endian 32-bit floats. */
    private static float[] readVector(@Nullable JsonNode value) {
        float[] vector;
        if (value != null && value.isString()) {
            vector = fromBase64(value.stringValue());
        } else if (value != null && value.isArray()) {
            vector = new float[value.size()];
            int i = 0;
            for (JsonNode number : value) {
                if (!number.isNumber()) {
                    throw malformed("a vector holds a value that is not a number");
                }
                vector[i++] = (float) number.doubleValue();
            }
        } else {
            throw malformed("a vector is neither a list of numbers nor a base64 string");
        }
        for (float number : vector) {
            if (!Float.isFinite(number)) {
                throw malformed("a vector holds a value that is not finite");
            }
        }
        return vector;
    }

    private static float[] fromBase64(String text) {
        byte[] bytes;
        try {
            // The decoder takes a text without its padding; the length shows that it is missing.
            bytes = text.length() % 4 == 0 ? Base64.getDecoder().decode(text) : null;
        } catch (IllegalArgumentException _) {
            bytes = null;
        }
        if (bytes == null || bytes.length % Float.BYTES != 0) {
            throw malformed("a vector is not base64 that holds whole 32-bit floats");
        }
        float[] vector = new float[bytes.length / Float.BYTES];
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(vector);
        return vector;
    }

    private static LlmProviderException malformed(String message) {
        return new LlmProviderError.Parse(message).toException();
    }
}
