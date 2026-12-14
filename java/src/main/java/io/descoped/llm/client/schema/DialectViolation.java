package io.descoped.llm.client.schema;

import java.util.Objects;

/**
 * First depth-first JSON Schema dialect violation reported by
 * {@link SchemaValidator#validateDialect(io.descoped.llm.client.json.JsonValue)}.
 *
 * @param path RFC 6901 JSON Pointer to the offending node (empty string for root)
 * @param reason human-readable violation reason
 */
public record DialectViolation(String path, String reason) {
    /** Compact constructor checking non-null fields. */
    public DialectViolation {
        Objects.requireNonNull(path, "path");
        Objects.requireNonNull(reason, "reason");
    }
}
