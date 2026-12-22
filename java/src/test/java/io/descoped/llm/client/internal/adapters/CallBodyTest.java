package io.descoped.llm.client.internal.adapters;

import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.descoped.llm.client.json.JsonValue;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/** The multipart body of a transcription or an image edit (spec §7.3). */
class CallBodyTest {
    @Test
    void everyFormHasARandomBoundary() {
        String one = boundary();
        assertTrue(one.matches("[0-9A-Za-z]{32,}"), one); // at least 128 random bits
        assertNotEquals(one, boundary());
    }

    private static String boundary() {
        List<CallBody.Field> fields = List.of(new CallBody.Field("model", "m"));
        CallBody body = CallBody.form(fields, List.of(), new JsonValue.JsonObject(Map.of()));
        return body.contentType().replace("multipart/form-data; boundary=", "");
    }
}
