package io.descoped.llm.client.internal.json;

import java.nio.ByteBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.StandardCharsets;

/** Decodes a vendor's bytes as UTF-8. */
public final class Utf8 {
    private Utf8() {}

    /**
     * Decodes bytes that must be UTF-8.
     *
     * @param bytes the bytes
     * @return the text
     * @throws CharacterCodingException if the bytes are not UTF-8
     */
    static String decodeStrict(byte[] bytes) throws CharacterCodingException {
        String text = new String(bytes, StandardCharsets.UTF_8);
        // Bytes that are not UTF-8 are U+FFFD now, as is one that was sent: only the decoder tells them
        // apart.
        if (text.indexOf('\uFFFD') >= 0) {
            StandardCharsets.UTF_8.newDecoder().decode(ByteBuffer.wrap(bytes));
        }
        return text;
    }

    /**
     * Decodes bytes as the WHATWG decoder does (spec §3): an invalid sequence becomes one U+FFFD per
     * maximal subpart.
     *
     * @param raw the bytes, which may be changed
     * @param length how many of them to decode
     * @return the text
     */
    public static String decodeReplacing(byte[] raw, int length) {
        // Java reads an encoded surrogate, ED A0..BF, as one sequence, so its first byte is replaced by
        // one that starts none.
        for (int i = 0; i + 1 < length; i++) {
            if (raw[i] == (byte) 0xED && (raw[i + 1] & 0xE0) == 0xA0) {
                raw[i] = (byte) 0xFF;
            }
        }
        return new String(raw, 0, length, StandardCharsets.UTF_8);
    }
}
