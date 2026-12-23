package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;

import io.descoped.llm.client.cassette.JcsCanonicalizer;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.schema.SchemaValidator;
import java.util.List;
import java.util.function.UnaryOperator;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

/**
 * JSON in a request that is nested deeper than Jackson writes, or than the stack goes, is {@code
 * configuration}: no exception of a dependency and no {@link StackOverflowError} (spec section
 * 2.6). How deep that is depends on the language, so the shared cases have none.
 */
class DeepJsonTest {
    private static JsonValue.JsonObject object(String key, JsonValue value) {
        return JsonValue.objectBuilder().put(key, value).build();
    }

    private static JsonValue.JsonObject nested(int levels, UnaryOperator<JsonValue> wrap) {
        JsonValue value = JsonValue.emptyObject();
        for (int i = 0; i < levels; i++) {
            value = wrap.apply(value);
        }
        return object("a", value);
    }

    private static JsonValue.JsonObject schema(int levels) {
        return JsonValue.objectBuilder()
                .put("type", "object")
                .put(
                        "properties",
                        nested(
                                levels,
                                items ->
                                        JsonValue.objectBuilder()
                                                .put("type", "array")
                                                .put("items", items)
                                                .build()))
                .put("required", new JsonValue.JsonArray(List.of(JsonValue.of("a"))))
                .put("additionalProperties", false)
                .build();
    }

    private static LlmRequest.Builder request(Message... messages) {
        return LlmRequest.builder("m", List.of(messages), 16);
    }

    private static List<LlmRequest> requests(int levels) {
        // A number at each level: the codec writes those of a call's input.
        JsonValue.JsonObject deep =
                nested(levels, a -> JsonValue.objectBuilder().put("a", 1).put("b", a).build());
        return List.of(
                request(Message.user("a"))
                        .tools(List.of(new ToolDefinition("f", "", schema(levels))))
                        .build(),
                request(
                                Message.user("a"),
                                new Message(
                                        Role.ASSISTANT,
                                        List.of(new ContentBlock.ToolUse("c", "f", deep, null))),
                                Message.toolResults(
                                        List.of(new ContentBlock.ToolResult("c", "", false))))
                        .build(),
                request(Message.user("a")).providerOptions(deep).build());
    }

    @ParameterizedTest
    @EnumSource(names = "SYSTEM_ONE", mode = EnumSource.Mode.EXCLUDE)
    void aRequestThatIsNestedTooDeeplyIsConfiguration(ProviderKind kind) {
        ProviderProfile profile =
                ProviderProfile.of(
                        ProviderProfileParams.builder("p", kind)
                                .baseUrl("http://127.0.0.1:1")
                                .build());
        try (ProviderCredential key = ProviderCredential.apiKey("sk-test");
                Provider provider = LlmProviders.create(profile, key, ClientOptions.DEFAULTS)) {
            Chat chat = provider.chat().orElseThrow();
            for (LlmRequest request : requests(200_000)) {
                assertConfiguration(() -> chat.dispatch(request));
            }
            // A call's input that goes out as a string has no limit of Jackson.
            LlmRequest tool = requests(600).getFirst();
            assertConfiguration(() -> chat.dispatch(tool));
        }
    }

    @Test
    void thePublicWalksOfDeepJsonThrowNoStackOverflow() {
        JsonValue deep = schema(200_000);
        assertConfiguration(() -> SchemaValidator.isStrictConformant(deep));
        assertConfiguration(() -> JcsCanonicalizer.requestDigest(requests(200_000).getFirst()));
        for (JsonValue value : List.of(schema(600), deep)) {
            assertEquals(
                    "JSON nested too deeply to write",
                    assertThrows(
                                    IllegalArgumentException.class, () -> JsonCodec.stringify(value))
                            .getMessage());
        }
    }

    private static void assertConfiguration(Runnable call) {
        assertInstanceOf(
                LlmProviderError.Configuration.class,
                assertThrows(LlmProviderException.class, call::run).error());
    }
}
