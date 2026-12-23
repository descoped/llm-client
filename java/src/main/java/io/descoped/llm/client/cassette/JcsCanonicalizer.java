package io.descoped.llm.client.cassette;

import io.descoped.llm.client.LlmRequest;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.nio.CharBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * RFC 8785 (JCS) canonical JSON serializer and deterministic SHA-256 request digest
 * ({@code spec/v0.3.md} §6.4).
 */
public final class JcsCanonicalizer {
    private static final long MAX_SAFE_INTEGER = 9_007_199_254_740_991L;
    private static final long MIN_SAFE_INTEGER = -9_007_199_254_740_991L;

    private JcsCanonicalizer() {}

    /**
     * Serializes any {@link JsonValue} according to RFC 8785 (JCS): UTF-16 code-unit key order
     * and ECMAScript {@code Number::toString} formatting.
     *
     * @param value JSON value
     * @return canonical JSON string
     */
    public static String canonicalize(JsonValue value) {
        Objects.requireNonNull(value, "value");
        StringBuilder out = new StringBuilder(128);
        writeJcs(value, out);
        return out.toString();
    }

    /**
     * Computes the lowercase hex SHA-256 digest over the RFC 8785 JCS canonical JSON of
     * {@code request}.
     *
     * @param request completion request
     * @return lowercase 64-char hex SHA-256 digest
     */
    public static String requestDigest(LlmRequest request) {
        Objects.requireNonNull(request, "request");
        try {
            String canonical = canonicalize(request.toJson());
            MessageDigest sha = MessageDigest.getInstance("SHA-256");
            sha.update(StandardCharsets.UTF_8.newEncoder().encode(CharBuffer.wrap(canonical)));
            return HexFormat.of().formatHex(sha.digest());
        } catch (StackOverflowError _) {
            throw new LlmProviderError.Configuration("the request's JSON is nested too deeply")
                    .toException();
        } catch (CharacterCodingException _) {
            // RFC 8785 takes I-JSON, whose text is well-formed.
            throw new LlmProviderError.Internal("request text is not well-formed Unicode")
                    .toException();
        } catch (NoSuchAlgorithmException ex) {
            throw new LlmProviderError.Internal("SHA-256 unavailable: " + ex.getMessage())
                    .toException();
        }
    }

    private static void writeJcs(JsonValue value, StringBuilder out) {
        switch (value) {
            case JsonValue.JsonNull _ -> out.append("null");
            case JsonValue.JsonBool(var b) -> out.append(b ? "true" : "false");
            case JsonValue.JsonNumber n -> writeJcsNumber(n, out);
            case JsonValue.JsonString(var s) -> writeJcsString(s, out);
            case JsonValue.JsonArray(var elements) -> {
                out.append('[');
                for (int i = 0; i < elements.size(); i++) {
                    if (i > 0) {
                        out.append(',');
                    }
                    writeJcs(elements.get(i), out);
                }
                out.append(']');
            }
            case JsonValue.JsonObject(var fields) -> {
                // Java String.compareTo compares unsigned UTF-16 code units, matching RFC 8785 §3.2.3.
                List<Map.Entry<String, JsonValue>> entries = new ArrayList<>(fields.entrySet());
                entries.sort(Comparator.comparing(Map.Entry::getKey));
                out.append('{');
                for (int i = 0; i < entries.size(); i++) {
                    if (i > 0) {
                        out.append(',');
                    }
                    Map.Entry<String, JsonValue> entry = entries.get(i);
                    writeJcsString(entry.getKey(), out);
                    out.append(':');
                    writeJcs(entry.getValue(), out);
                }
                out.append('}');
            }
        }
    }

    private static void writeJcsNumber(JsonValue.JsonNumber num, StringBuilder out) {
        var exact = num.exactLong();
        if (exact.isPresent()) {
            long l = exact.get();
            if (l >= MIN_SAFE_INTEGER && l <= MAX_SAFE_INTEGER) {
                out.append(l);
                return;
            }
        }
        writeJcsDouble(num.doubleValue(), out);
    }

    private static void writeJcsDouble(double val, StringBuilder out) {
        if (!Double.isFinite(val)) {
            throw new LlmProviderError.Internal(
                            "non-finite floating point number not allowed in JCS")
                    .toException();
        }
        if (val == 0.0) {
            out.append('0');
            return;
        }
        if (val < 0.0) {
            out.append('-');
        }
        // JDK 19+ Double.toString uses Schubfach (exact shortest round-trip significant digits).
        String s = Double.toString(Math.abs(val));
        int eIdx = s.indexOf('E');
        if (eIdx < 0) {
            out.append(s.endsWith(".0") ? s.substring(0, s.length() - 2) : s);
            return;
        }

        String mant = s.substring(0, eIdx);
        int exp = Integer.parseInt(s.substring(eIdx + 1));
        if (mant.endsWith(".0")) {
            mant = mant.substring(0, mant.length() - 2);
        }
        if (exp >= -6 && exp < 21) {
            writePositional(mant.replace(".", ""), exp, out);
        } else {
            out.append(mant).append('e');
            if (exp >= 0) {
                out.append('+');
            }
            out.append(exp);
        }
    }

    /**
     * The significant digits written without an exponent, the first of them at the power of ten
     * {@code exp}: ECMAScript's Number::toString for {@code -7 < exp < 21} (RFC 8785, section
     * 3.2.2.3).
     */
    private static void writePositional(String digits, int exp, StringBuilder out) {
        if (exp < 0) {
            out.append("0.").repeat('0', -exp - 1).append(digits);
            return;
        }
        int intLen = exp + 1;
        if (intLen >= digits.length()) {
            out.append(digits).repeat('0', intLen - digits.length());
        } else {
            out.append(digits, 0, intLen).append('.').append(digits, intLen, digits.length());
        }
    }

    private static void writeJcsString(String s, StringBuilder out) {
        out.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"' -> out.append("\\\"");
                case '\\' -> out.append("\\\\");
                case '\b' -> out.append("\\b");
                case '\f' -> out.append("\\f");
                case '\n' -> out.append("\\n");
                case '\r' -> out.append("\\r");
                case '\t' -> out.append("\\t");
                default -> {
                    if (c < 0x20) {
                        out.append(String.format("\\u%04x", (int) c));
                    } else {
                        out.append(c);
                    }
                }
            }
        }
        out.append('"');
    }
}
