package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import java.util.Locale;

/**
 * Storage backend used to hold outbound secret bytes at rest in {@link ProviderCredential},
 * provider-owned credential copies and {@link ClientIdentity}.
 *
 * <p>{@link #HEAP} is the default and requires no optional dependencies or JVM native-access flags.
 * {@link #SAFE_BUFFERS} is an opt-in hardened backend backed by the optional {@code
 * io.descoped.safe:safe-buffers} module (guarded off-heap native memory via JDK FFM), enabled
 * either programmatically or globally via {@code -D}{@value #SYSTEM_PROPERTY}{@code =true}.
 */
public enum SecretStorage {
    /**
     * Private mutable {@code byte[]} on the JVM heap, redacted in all string/log projections and
     * zeroed in place when closed. Requires no optional dependencies or JVM launch flags.
     */
    HEAP,

    /**
     * Opt-in off-heap guarded native memory backed by the optional {@code
     * io.descoped.safe:safe-buffers} dependency. Requires {@code io.descoped.safe:safe-buffers} on
     * the module path or classpath and JDK native access ({@code
     * --enable-native-access=io.descoped.safe} on the module path, or {@code
     * --enable-native-access=ALL-UNNAMED} on the classpath). On the module path the application
     * must also resolve the module, with {@code requires io.descoped.safe;} or {@code --add-modules
     * io.descoped.safe}. Fails closed with {@link LlmProviderError.Configuration} when unavailable.
     */
    SAFE_BUFFERS;

    /**
     * System property that opts default {@link ProviderCredential} and {@link ClientIdentity}
     * factories into {@link #SAFE_BUFFERS} when set to {@code "true"} (case-insensitive).
     */
    public static final String SYSTEM_PROPERTY = "io.descoped.llm.client.safeBuffers";

    /**
     * Resolves the default storage backend from the {@value #SYSTEM_PROPERTY} system property.
     *
     * <p>Returns {@link #HEAP} when unset, blank, or {@code "false"}; returns {@link #SAFE_BUFFERS}
     * when {@code "true"}; fails closed with {@link LlmProviderError.Configuration} on any other
     * value.
     *
     * @return resolved default storage backend
     */
    public static SecretStorage defaultStorage() {
        String raw = System.getProperty(SYSTEM_PROPERTY);
        if (raw == null) {
            return HEAP;
        }
        String trimmed = raw.trim().toLowerCase(Locale.ROOT);
        if (trimmed.isEmpty() || "false".equals(trimmed)) {
            return HEAP;
        }
        if ("true".equals(trimmed)) {
            return SAFE_BUFFERS;
        }
        throw new LlmProviderError.Configuration(
                        "Invalid value for system property '"
                                + SYSTEM_PROPERTY
                                + "': expected 'true' or 'false'")
                .toException();
    }
}
