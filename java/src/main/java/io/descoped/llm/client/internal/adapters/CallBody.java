package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.json.JsonValue;
import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.security.SecureRandom;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.HexFormat;
import java.util.List;
import java.util.Set;

/**
 * The body of a call that may upload files ({@code spec/v0.3.md} §7.3, §7.4): JSON, or {@code
 * multipart/form-data}. It is put together before the call, the provider options in it, and
 * encoded at each attempt, once the attempt is admitted (§6.2.1): text that is not well-formed
 * fails then, with {@code configuration}, and nothing is sent.
 */
sealed interface CallBody {
    /** The {@code Content-Type} of the body. */
    String contentType();

    /** The bytes of the body; text that is not well-formed is {@code configuration}. */
    byte[] encode();

    /** One text part of a form. */
    record Field(String name, String value) {}

    /** One file of a form. */
    record File(String name, String filename, String mediaType, byte[] bytes) {}

    /** The JSON body with the provider options in it. */
    static CallBody json(JsonValue.JsonObject body, JsonValue.JsonObject options) {
        return new Json(ProviderOptions.addTo(body, options));
    }

    /** A form (RFC 7578): the text parts, then the provider options, then the files. */
    static CallBody form(List<Field> fields, List<File> files, JsonValue.JsonObject options) {
        Set<String> taken = new HashSet<>();
        List<Field> texts = new ArrayList<>(fields);
        fields.forEach(field -> taken.add(field.name()));
        files.forEach(file -> taken.add(file.name()));
        ProviderOptions.forEachPart(
                options, taken, (name, value) -> texts.add(new Field(name, value)));
        return new Form(Form.newBoundary(), List.copyOf(texts), List.copyOf(files));
    }

    /** A JSON body. */
    record Json(JsonValue.JsonObject body) implements CallBody {
        @Override
        public String contentType() {
            return "application/json";
        }

        @Override
        public byte[] encode() {
            return AdapterSupport.jsonBody(body);
        }
    }

    /** A form whose boundary is chosen once, so every attempt of a call sends the same body. */
    record Form(String boundary, List<Field> texts, List<File> files) implements CallBody {
        private static final SecureRandom RANDOM = new SecureRandom();

        private static String newBoundary() {
            byte[] random = new byte[32];
            RANDOM.nextBytes(random);
            return HexFormat.of().formatHex(random);
        }

        @Override
        public String contentType() {
            return "multipart/form-data; boundary=" + boundary;
        }

        @Override
        public byte[] encode() {
            String start = "--" + boundary + "\r\nContent-Disposition: form-data; name=\"";
            StringBuilder text = new StringBuilder();
            for (Field field : texts) {
                text.append(start)
                        .append(field.name())
                        .append("\"\r\n\r\n")
                        .append(field.value())
                        .append("\r\n");
            }
            int size = files.stream().mapToInt(file -> file.bytes().length + 256).sum();
            ByteArrayOutputStream content = new ByteArrayOutputStream(size + 1024);
            content.writeBytes(utf8(text.toString()));
            for (File file : files) {
                content.writeBytes(
                        utf8(
                                start
                                        + file.name()
                                        + "\"; filename=\""
                                        + file.filename()
                                        + "\"\r\nContent-Type: "
                                        + file.mediaType()
                                        + "\r\n\r\n"));
                content.writeBytes(file.bytes());
                content.writeBytes(utf8("\r\n"));
            }
            content.writeBytes(utf8("--" + boundary + "--\r\n"));
            return content.toByteArray();
        }

        private static byte[] utf8(String text) {
            return AdapterSupport.requireWellFormed(text).getBytes(StandardCharsets.UTF_8);
        }
    }
}
