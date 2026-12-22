package io.descoped.llm.client;

/** Punycode (RFC 3492), as far as a host's {@code xn--} labels need it (spec §2.3). */
final class Punycode {
    /** U+0080 to U+009F are controls: no host name holds one. */
    private static final long LAST_CONTROL = 0x9F;

    /** Far above every offset a code point can have in a label, far below an overflow. */
    private static final long MAX_OFFSET = Integer.MAX_VALUE;

    private Punycode() {}

    /**
     * Whether a host's label is what it says it is: one that starts with {@code xn--} in any case
     * holds the Punycode of code points beyond ASCII, none of them a control. Any other label is as it
     * is.
     */
    static boolean isAsciiOrPunycode(String label) {
        return !label.regionMatches(true, 0, "xn--", 0, 4) || isPunycode(label.substring(4));
    }

    /** The decoder of RFC 3492 section 6.2, which checks each code point and keeps none. */
    private static boolean isPunycode(String encoded) {
        // A '-' with nothing before it separates nothing, and it is no digit.
        int basicLength = Math.max(encoded.lastIndexOf('-'), 0);
        int at = basicLength > 0 ? basicLength + 1 : 0;
        if (at == encoded.length()) {
            return false;
        }
        long length = basicLength;
        long codePoint = 0x80;
        long offset = 0;
        long bias = 72;
        while (at < encoded.length()) {
            long before = offset;
            long weight = 1;
            for (long k = 36; ; k += 36) {
                int digit = at < encoded.length() ? digit(encoded.charAt(at++)) : -1;
                offset += digit * weight;
                if (digit < 0 || offset > MAX_OFFSET) {
                    return false;
                }
                long threshold = Math.clamp(k - bias, 1, 26);
                if (digit < threshold) {
                    break;
                }
                weight *= 36 - threshold;
            }
            length++;
            bias = adapt(offset - before, length, length == basicLength + 1);
            codePoint += offset / length;
            offset = offset % length + 1;
            boolean surrogate =
                    codePoint >= Character.MIN_SURROGATE && codePoint <= Character.MAX_SURROGATE;
            if (codePoint <= LAST_CONTROL || codePoint > Character.MAX_CODE_POINT || surrogate) {
                return false;
            }
        }
        return true;
    }

    private static int digit(char c) {
        if (c >= 'a' && c <= 'z') {
            return c - 'a';
        }
        if (c >= 'A' && c <= 'Z') {
            return c - 'A';
        }
        return c >= '0' && c <= '9' ? c - '0' + 26 : -1;
    }

    /** The bias of the next offset (RFC 3492 section 6.1). */
    private static long adapt(long offset, long length, boolean first) {
        long delta = offset / (first ? 700 : 2);
        delta += delta / length;
        long k = 0;
        while (delta > 455) {
            delta /= 35;
            k += 36;
        }
        return k + 36 * delta / (delta + 38);
    }
}
