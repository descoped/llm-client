package io.descoped.llm.client.internal;

import java.util.Comparator;

/** The one string order of the spec: by Unicode code point, never by UTF-16 code unit. */
public final class CodePointOrder {
    private CodePointOrder() {}

    /** Orders strings by Unicode code point ({@code spec/v0.3.md} §5.1, §5.2). */
    public static final Comparator<String> CODE_POINT_ORDER =
            (a, b) -> {
                int i = 0;
                int j = 0;
                while (i < a.length() && j < b.length()) {
                    int ca = a.codePointAt(i);
                    int cb = b.codePointAt(j);
                    if (ca != cb) {
                        return Integer.compare(ca, cb);
                    }
                    i += Character.charCount(ca);
                    j += Character.charCount(cb);
                }
                return Integer.compare(a.length() - i, b.length() - j);
            };
}
