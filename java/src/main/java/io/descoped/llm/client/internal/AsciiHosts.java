package io.descoped.llm.client.internal;

import java.net.IDN;
import java.net.URI;
import java.net.URISyntaxException;
import java.util.Optional;

/**
 * The form of a {@code base_url} that {@code java.net.http} can send to. A profile keeps its
 * {@code base_url} as written, as the other languages do (spec §2.3); only the request is built
 * from this form.
 */
public final class AsciiHosts {

    private AsciiHosts() {}

    /**
     * The URL itself when {@code java.net.URI} reads a server host from it. Otherwise ({@code
     * java.net.URI} falls back to a registry-based authority for an internationalized host such
     * as {@code exämple.com}) the URL with that host in its IDNA ASCII form ({@code
     * xn--exmple-cua.com}), as the other languages' HTTP stacks send it. Empty when the host has no
     * such form (an underscore, an empty label, a compatibility form of a URL delimiter).
     */
    public static Optional<String> requestForm(String url) {
        URI uri;
        try {
            uri = new URI(url);
        } catch (URISyntaxException ex) {
            return Optional.empty();
        }
        if (uri.getHost() != null) {
            return Optional.of(url);
        }
        String authority = uri.getRawAuthority();
        if (authority == null) {
            return Optional.empty();
        }
        int colon = authority.lastIndexOf(':');
        String host = colon >= 0 ? authority.substring(0, colon) : authority;
        String port = colon >= 0 ? authority.substring(colon) : "";
        int at = url.indexOf("://") + 3;
        try {
            // STD3 rules refuse a host that maps to an ASCII delimiter: IDNA's NFKC mapping turns a
            // full-width @ ? # or : into the real one, which would add userinfo, a query, a
            // fragment or a port the profile's checks never saw.
            String asciiHost = IDN.toASCII(host, IDN.USE_STD3_ASCII_RULES);
            String ascii =
                    url.substring(0, at) + asciiHost + port + url.substring(at + authority.length());
            URI reparsed = new URI(ascii);
            if (asciiHost.equalsIgnoreCase(reparsed.getHost())
                    && reparsed.getRawUserInfo() == null
                    && reparsed.getRawQuery() == null
                    && reparsed.getRawFragment() == null) {
                return Optional.of(ascii);
            }
        } catch (IllegalArgumentException | URISyntaxException ex) {
            // Falls through: the host has no form java.net.http can send to.
        }
        return Optional.empty();
    }

    /** The request form of a {@code base_url} a profile has already validated. */
    public static String requestBase(String validatedUrl) {
        return requestForm(validatedUrl)
                .orElseThrow(() -> new IllegalStateException("base_url was not validated"));
    }
}
