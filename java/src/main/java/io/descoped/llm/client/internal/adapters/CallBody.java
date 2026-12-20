package io.descoped.llm.client.internal.adapters;

import io.descoped.llm.client.json.JsonValue;
import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.security.SecureRandom;
import java.util.HashSet;
import java.util.HexFormat;
import java.util.List;
import java.util.Set;
import java.util.function.BiConsumer;

/**
 * The body of a call that may upload files ({@code spec/v0.1.md} §7.3, §7.4): JSON, or {@code
 * multipart/form-data}.
 */
record CallBody(String contentType, byte[] content) {
    private static final SecureRandom RANDOM = new SecureRandom();

    /** One text part of a form. */
    record Field(String name, String value) {}

    /** One file of a form. */
    record File(String name, String filename, String mediaType, byte[] bytes) {}

    /** The JSON body with the provider options in it. */
    static CallBody json(JsonValue.JsonObject body, JsonValue.JsonObject options) {
        return new CallBody(
                "application/json",
                AdapterSupport.jsonBody(ProviderOptions.addTo(body, options)));
    }

    /** A form (RFC 7578): the text parts, then the provider options, then the files. */
    static CallBody form(List<Field> fields, List<File> files, JsonValue.JsonObject options) {
        byte[] random = new byte[32];
        RANDOM.nextBytes(random);
        String boundary = HexFormat.of().formatHex(random);
        String start = "--" + boundary + "\r\nContent-Disposition: form-data; name=\"";
        Set<String> taken = new HashSet<>();
        StringBuilder texts = new StringBuilder();
        BiConsumer<String, String> add =
                (name, value) ->
                        texts.append(start)
                                .append(name)
                                .append("\"\r\n\r\n")
                                .append(value)
                                .append("\r\n");
        for (Field field : fields) {
            taken.add(field.name());
            add.accept(field.name(), field.value());
        }
        files.forEach(file -> taken.add(file.name()));
        ProviderOptions.forEachPart(options, taken, add);

        int size = files.stream().mapToInt(file -> file.bytes().length + 256).sum();
        ByteArrayOutputStream content = new ByteArrayOutputStream(size + 1024);
        content.writeBytes(utf8(texts.toString()));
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
        return new CallBody("multipart/form-data; boundary=" + boundary, content.toByteArray());
    }

    private static byte[] utf8(String text) {
        return AdapterSupport.requireWellFormed(text).getBytes(StandardCharsets.UTF_8);
    }
}
