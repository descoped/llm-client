package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.McpServer;
import io.descoped.llm.client.ProviderCredential;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.internal.egress.SentSecret;
import io.descoped.llm.client.json.JsonValue;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Function;
import org.jspecify.annotations.Nullable;

/**
 * Writes the token of an MCP server's {@code authorization} into the request body ({@code
 * spec/v0.3.md} §7). The credential keeps its bytes behind its own package, so {@link McpServer}
 * installs the reader when its class is initialized, which is before any server exists.
 */
public final class McpTokens {
    private static final AtomicReference<@Nullable Function<ProviderCredential, String>> READER =
            new AtomicReference<>();
    private static final AtomicReference<@Nullable Function<ProviderCredential, SentSecret>>
            COPIER = new AtomicReference<>();

    private McpTokens() {}

    /**
     * Installs the reader and the copier; only the first install counts.
     *
     * @param reader reads the token of an {@code oauth_bearer} credential
     * @param copier copies the token of an {@code oauth_bearer} credential for a call to keep
     */
    public static void install(
            Function<ProviderCredential, String> reader,
            Function<ProviderCredential, SentSecret> copier) {
        READER.compareAndSet(null, Objects.requireNonNull(reader, "reader"));
        COPIER.compareAndSet(null, Objects.requireNonNull(copier, "copier"));
    }

    /**
     * The MCP tokens of one request body ({@code spec/v0.3.md} §6.2.1, step 2). The body is put
     * together once, before the first attempt and with the provider options merged in, holding a
     * slot where each token goes; {@link #encode} writes it at each attempt with every token read
     * from its credential then. A slot is a string of its own, found by identity and never by its
     * text, so no text of the caller can take a token's place. It reads as {@code
     * <redacted:oauth_bearer:0>}, so a body kept while the call runs holds no token.
     */
    static final class Slots {
        private static final String REDACTED = "<redacted:oauth_bearer:";

        private record Slot(ProviderCredential credential, String prefix) {}

        private final Map<String, Slot> slots = new IdentityHashMap<>();

        /**
         * The slot of the server's token, {@code prefix} before it; null when the server has no
         * {@code authorization}.
         */
        @Nullable String slot(McpServer server, String prefix) {
            ProviderCredential credential = server.authorization();
            if (credential == null) {
                return null;
            }
            // Made at run time, so a string of its own.
            String slot = REDACTED + slots.size() + ">";
            slots.put(slot, new Slot(credential, prefix));
            return slot;
        }

        /**
         * A copy of each token the body holds, for the call to keep out of its errors ({@code
         * spec/v0.3.md} §2.6) and to close, added to {@code copies} as it is made: a credential
         * closed by then is {@code configuration}.
         */
        void copies(List<SentSecret> copies) {
            for (Slot slot : slots.values()) {
                copies.add(installed(COPIER).apply(slot.credential()));
            }
        }

        /**
         * The body's bytes for one attempt, each token read now: a credential closed by then is
         * {@code configuration}, and text that is not well-formed too.
         */
        byte[] encode(JsonValue body) {
            if (slots.isEmpty()) {
                return AdapterSupport.jsonBody(body);
            }
            int[] filled = {0};
            JsonValue written = fill(body, installed(READER), filled);
            if (filled[0] != slots.size()) {
                throw new LlmProviderError.Internal("an MCP token has no place in the body")
                        .toException();
            }
            return AdapterSupport.jsonBody(written);
        }

        private static <T> Function<ProviderCredential, T> installed(
                AtomicReference<@Nullable Function<ProviderCredential, T>> function) {
            Function<ProviderCredential, T> found = function.get();
            if (found == null) {
                throw new LlmProviderError.Internal("the MCP token reader is not installed")
                        .toException();
            }
            return found;
        }

        private JsonValue fill(
                JsonValue value, Function<ProviderCredential, String> reader, int[] filled) {
            return switch (value) {
                case JsonValue.JsonString string -> {
                    Slot slot = slots.get(string.value());
                    if (slot == null) {
                        yield string;
                    }
                    filled[0]++;
                    yield JsonValue.of(slot.prefix() + reader.apply(slot.credential()));
                }
                case JsonValue.JsonArray(var elements) ->
                        JsonValue.array(
                                elements.stream()
                                        .map(element -> fill(element, reader, filled))
                                        .toList());
                case JsonValue.JsonObject object -> {
                    Map<String, JsonValue> fields =
                            LinkedHashMap.newLinkedHashMap(object.fields().size());
                    object.fields()
                            .forEach((key, field) -> fields.put(key, fill(field, reader, filled)));
                    yield new JsonValue.JsonObject(fields);
                }
                case JsonValue.JsonNull nothing -> nothing;
                case JsonValue.JsonBool bool -> bool;
                case JsonValue.JsonNumber number -> number;
            };
        }
    }
}
