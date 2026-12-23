package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;

import io.descoped.llm.client.internal.json.JacksonBridge;
import io.descoped.llm.client.json.JsonValue;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import org.junit.jupiter.api.Test;

/**
 * The size of an answer is bounded by the body limits (spec section 6.1) and by nothing below them:
 * an image of 75 MB is one base64 string longer than Jackson takes by default.
 */
final class JsonLimitsTest {

    @Test
    void aStringOrNameAsLongAsABodyAllowsIsRead() {
        byte[] prefix = "{\"data\":\"".getBytes(StandardCharsets.UTF_8);
        int length = 100_000_004;
        byte[] body = new byte[prefix.length + length + 2];
        Arrays.fill(body, (byte) 'A');
        System.arraycopy(prefix, 0, body, 0, prefix.length);
        body[body.length - 2] = '"';
        body[body.length - 1] = '}';
        var answer = assertInstanceOf(JsonValue.JsonObject.class, JacksonBridge.parse(body));
        var data = assertInstanceOf(JsonValue.JsonString.class, answer.get("data"));
        assertEquals(length, data.value().length());

        String name = "a".repeat(60_000);
        assertInstanceOf(
                JsonValue.JsonObject.class, JacksonBridge.parse("{\"" + name + "\":1}"));
    }
}
