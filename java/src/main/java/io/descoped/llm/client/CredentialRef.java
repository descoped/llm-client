package io.descoped.llm.client;

import java.util.Objects;

/**
 * Validated ASCII credential reference identifier matching
 * {@code ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$} ({@code spec/v0.1.md} §2.2).
 *
 * @param value validated identifier string
 */
public record CredentialRef(String value) implements Comparable<CredentialRef> {

    /**
     * Compact constructor validating the identifier grammar.
     *
     * @param value raw identifier
     * @throws IllegalArgumentException if invalid
     */
    public CredentialRef {
        Objects.requireNonNull(value, "value");
        if (!isValidIdentifier(value)) {
            throw new IllegalArgumentException(
                    "identifier '" + value + "' must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$");
        }
    }

    /**
     * Validates an ASCII profile or credential reference identifier.
     *
     * @param s candidate identifier
     * @return {@code true} if valid
     */
    public static boolean isValidIdentifier(String s) {
        if (s == null || s.isEmpty() || s.length() > 64) {
            return false;
        }
        char first = s.charAt(0);
        if (!isAsciiAlphanumeric(first)) {
            return false;
        }
        for (int i = 1; i < s.length(); i++) {
            char c = s.charAt(i);
            if (!isAsciiAlphanumeric(c) && c != '.' && c != '_' && c != '-') {
                return false;
            }
        }
        return true;
    }

    private static boolean isAsciiAlphanumeric(char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
    }

    @Override
    public int compareTo(CredentialRef other) {
        return this.value.compareTo(other.value);
    }

    @Override
    public String toString() {
        return value;
    }
}
