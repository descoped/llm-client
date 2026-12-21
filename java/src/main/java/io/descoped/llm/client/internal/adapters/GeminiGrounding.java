package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.Citation;
import io.descoped.llm.client.json.JsonValue;
import java.nio.ByteBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/**
 * What a Gemini candidate says about its sources (spec §7), collected over the events of a stream,
 * and the answer's text, which the places in it refer to.
 */
final class GeminiGrounding {
    private static final List<String> METADATA_FIELDS = List.of("groundingMetadata", "urlContextMetadata");

    private final Map<String, Map<String, JsonValue>> metadata = new LinkedHashMap<>();
    private final StringBuilder answer = new StringBuilder();
    /** Where the last text block begins in {@link #answer}. */
    private int blockStart;

    private boolean blockOpen;

    /** Part of the last text block, in code points. */
    private record Span(long start, long end) {}

    void addText(String text) {
        if (!blockOpen) {
            blockStart = answer.length();
            blockOpen = true;
        }
        answer.append(text);
    }

    void closeText() {
        blockOpen = false;
    }

    /** Joins the lists and lets any other later value replace the earlier one. */
    void add(JsonValue.JsonObject candidate) {
        for (String name : METADATA_FIELDS) {
            candidate
                    .getObject(name)
                    .ifPresent(
                            later -> {
                                Map<String, JsonValue> held =
                                        metadata.computeIfAbsent(name, _ -> new LinkedHashMap<>());
                                later.fields()
                                        .forEach(
                                                (key, value) ->
                                                        held.merge(
                                                                key, value, GeminiGrounding::join));
                            });
        }
    }

    private static JsonValue join(JsonValue earlier, JsonValue later) {
        if (earlier instanceof JsonValue.JsonArray(var first)
                && later instanceof JsonValue.JsonArray(var second)) {
            List<JsonValue> all = new ArrayList<>(first);
            all.addAll(second);
            return JsonValue.array(all);
        }
        return later;
    }

    /** The metadata collected so far, which is then forgotten. */
    Optional<JsonValue.JsonObject> takeMetadata() {
        if (metadata.isEmpty()) {
            return Optional.empty();
        }
        JsonValue.JsonObject.Builder data = JsonValue.objectBuilder();
        metadata.forEach((name, fields) -> data.put(name, new JsonValue.JsonObject(fields)));
        metadata.clear();
        return Optional.of(data.build());
    }

    List<Citation> citations() {
        Map<String, JsonValue> grounding = metadata.getOrDefault("groundingMetadata", Map.of());
        if (!(grounding.get("groundingSupports") instanceof JsonValue.JsonArray(var supports))
                || !(grounding.get("groundingChunks") instanceof JsonValue.JsonArray(var sources))) {
            return List.of();
        }
        byte[] bytes = answer.toString().getBytes(StandardCharsets.UTF_8);
        int from = answer.substring(0, blockStart).getBytes(StandardCharsets.UTF_8).length;
        List<Citation> found = new ArrayList<>();
        for (JsonValue item : supports) {
            if (!(item instanceof JsonValue.JsonObject support)
                    || !(support.get("groundingChunkIndices")
                            instanceof JsonValue.JsonArray(var indices))) {
                continue;
            }
            Optional<Span> span = support.getObject("segment").flatMap(s -> span(s, bytes, from));
            for (JsonValue index : indices) {
                index.asNumber()
                        .flatMap(JsonValue.JsonNumber::exactLong)
                        .filter(at -> at >= 0 && at < sources.size())
                        .flatMap(at -> sources.get(at.intValue()).asObject())
                        .flatMap(source -> citation(source, span))
                        .ifPresent(found::add);
            }
        }
        return found;
    }

    /** The source a grounding chunk names: a web page, or text of a stored file (spec §7). */
    private static Optional<Citation> citation(JsonValue.JsonObject chunk, Optional<Span> span) {
        Optional<JsonValue.JsonObject> web = chunk.getObject("web");
        JsonValue.JsonObject source =
                web.or(() -> chunk.getObject("retrievedContext"))
                        .orElse(JsonValue.JsonObject.EMPTY);
        String url = AdapterSupport.nonEmpty(source, "uri").orElse(null);
        String title = AdapterSupport.nonEmpty(source, "title").orElse(null);
        if (url == null && (title == null || web.isPresent())) {
            return Optional.empty();
        }
        return Optional.of(
                new Citation(
                        url,
                        null,
                        null,
                        title,
                        web.isPresent()
                                ? null
                                : AdapterSupport.nonEmpty(source, "text").orElse(null),
                        web.isPresent()
                                ? null
                                : AdapterSupport.tokenCount(source, "pageNumber").orElse(null),
                        span.map(Span::start).orElse(null),
                        span.map(Span::end).orElse(null),
                        null));
    }

    /** A segment's bytes of the answer as code points of the last text block. */
    private static Optional<Span> span(JsonValue.JsonObject segment, byte[] answer, int from) {
        JsonValue rawStart = segment.get("startIndex");
        Optional<Long> start =
                rawStart == null || rawStart.isNull()
                        ? Optional.of(0L)
                        : AdapterSupport.tokenCount(segment, "startIndex");
        Optional<Long> end = AdapterSupport.tokenCount(segment, "endIndex");
        if (start.isEmpty()
                || end.isEmpty()
                || start.get() < from
                || end.get() <= start.get()
                || end.get() > answer.length) {
            return Optional.empty();
        }
        int first = start.get().intValue();
        Optional<String> before = decode(answer, from, first);
        Optional<String> cited = decode(answer, first, end.get().intValue());
        if (before.isEmpty()
                || cited.isEmpty()
                || segment.getString("text").filter(t -> !t.equals(cited.get())).isPresent()) {
            return Optional.empty();
        }
        long at = before.get().codePoints().count();
        return Optional.of(new Span(at, at + cited.get().codePoints().count()));
    }

    /** The text in {@code bytes}, empty when the range cuts a character. */
    private static Optional<String> decode(byte[] bytes, int from, int to) {
        try {
            return Optional.of(
                    StandardCharsets.UTF_8
                            .newDecoder()
                            .decode(ByteBuffer.wrap(bytes, from, to - from))
                            .toString());
        } catch (CharacterCodingException _) {
            // The range cuts a character in two.
            return Optional.empty();
        }
    }
}
