package io.descoped.llm.client;

import java.util.Objects;

/**
 * Secret-free projection of outbound credential kind safe for UI, health, and status output
 * ({@code spec/v0.1.md} §2.1).
 */
public enum ProviderAuthMode {
    /** Authless local loopback or unauthenticated provider. */
    UNSPECIFIED("unspecified"),
    /** API key authentication. */
    API_KEY("api_key"),
    /** OAuth Bearer token authentication. */
    OAUTH_BEARER("oauth_bearer"),
    /** Google Cloud Application Default Credentials (Vertex AI). */
    GCP_ADC("gcp_adc");

    private final String wireValue;

    ProviderAuthMode(String wireValue) {
        this.wireValue = wireValue;
    }

    /**
     * Returns the normative snake_case wire string.
     *
     * @return wire string
     */
    public String wireValue() {
        return wireValue;
    }

    /**
     * Parses a normative snake_case string into a {@link ProviderAuthMode}.
     *
     * @param raw wire string
     * @return auth mode
     * @throws IllegalArgumentException if unknown
     */
    public static ProviderAuthMode fromWireValue(String raw) {
        Objects.requireNonNull(raw, "raw");
        return switch (raw) {
            case "unspecified" -> UNSPECIFIED;
            case "api_key" -> API_KEY;
            case "oauth_bearer" -> OAUTH_BEARER;
            case "gcp_adc" -> GCP_ADC;
            default -> throw new IllegalArgumentException("Unknown ProviderAuthMode: '" + raw + "'");
        };
    }
}
