package io.descoped.llm.client.egress;

import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.error.RateLimitReason;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import java.time.Duration;
import java.time.Instant;
import java.time.ZoneOffset;
import java.time.ZonedDateTime;
import java.time.format.DateTimeFormatter;
import java.time.format.DateTimeFormatterBuilder;
import java.time.format.DateTimeParseException;
import java.time.temporal.ChronoField;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/** The delay hint and rate-limit reason of a failed attempt ({@code spec/v0.1.md} §6.2.4). */
final class DelayHints {
    private static final DateTimeFormatter IMF_FIXDATE_FORMATTER =
            DateTimeFormatter.ofPattern("EEE, dd MMM yyyy HH:mm:ss 'GMT'", Locale.US)
                    .withZone(ZoneOffset.UTC);
    private static final DateTimeFormatter ASCTIME_FORMATTER =
            DateTimeFormatter.ofPattern("EEE MMM ppd HH:mm:ss yyyy", Locale.US)
                    .withZone(ZoneOffset.UTC);

    /** The OpenAI-family {@code error.code} values that mean the account's quota is spent. */
    private static final Set<String> OPENAI_QUOTA_CODES =
            Set.of(
                    "insufficient_quota",
                    "credit_balance_exhausted",
                    "project_spend_limit_exceeded",
                    "organization_spend_limit_exceeded");

    private DelayHints() {}

    static Optional<Duration> parse(Map<String, List<String>> headers, Instant now) {
        Objects.requireNonNull(headers, "headers");
        Objects.requireNonNull(now, "now");
        String ms = first(headers, "retry-after-ms");
        if (ms != null) {
            Long millis = parseUnsigned(ms);
            if (millis != null) {
                return Optional.of(Duration.ofMillis(millis));
            }
        }
        String value = first(headers, "retry-after");
        if (value == null) {
            return Optional.empty();
        }
        Long secs = parseUnsigned(value);
        if (secs != null) {
            return Optional.of(
                    Duration.ofMillis(secs > Long.MAX_VALUE / 1000 ? Long.MAX_VALUE : secs * 1000));
        }
        return parseHttpDate(trimOws(value), now)
                .map(target -> Duration.between(now, target))
                .map(delta -> delta.isNegative() ? Duration.ZERO : Duration.ofMillis(delta.toMillis()));
    }

    static RateLimitReason rateLimitReason(ProviderKind kind, byte[] body) {
        Objects.requireNonNull(kind, "kind");
        Objects.requireNonNull(body, "body");
        boolean quota =
                switch (kind) {
                    case OPENAI, OPENAI_COMPATIBLE ->
                            errorObject(body)
                                    .flatMap(error -> error.getString("code"))
                                    .filter(OPENAI_QUOTA_CODES::contains)
                                    .isPresent();
                    case ANTHROPIC ->
                            errorObject(body)
                                    .flatMap(error -> error.getObject("details"))
                                    .flatMap(details -> details.getString("error_code"))
                                    .filter("enforced_spend_limit_reached"::equals)
                                    .isPresent();
                    case GEMINI, OPENROUTER -> false;
                };
        return quota ? RateLimitReason.QUOTA : RateLimitReason.RATE;
    }

    private static Optional<JsonValue.JsonObject> errorObject(byte[] body) {
        try {
            return JsonCodec.parse(body).asObject().flatMap(root -> root.getObject("error"));
        } catch (IllegalArgumentException notJson) {
            return Optional.empty();
        }
    }

    /** The first value of the header named {@code lowerName}, matched case-insensitively. */
    private static @Nullable String first(Map<String, List<String>> headers, String lowerName) {
        for (Map.Entry<String, List<String>> entry : headers.entrySet()) {
            List<String> values = entry.getValue();
            if (entry.getKey().equalsIgnoreCase(lowerName) && values != null && !values.isEmpty()) {
                return values.getFirst();
            }
        }
        return null;
    }

    /** Trims ASCII space and horizontal tab only, never other whitespace (RFC 9110 OWS). */
    private static String trimOws(String value) {
        int start = 0;
        int end = value.length();
        while (start < end && (value.charAt(start) == ' ' || value.charAt(start) == '\t')) {
            start++;
        }
        while (end > start && (value.charAt(end - 1) == ' ' || value.charAt(end - 1) == '\t')) {
            end--;
        }
        return value.substring(start, end);
    }

    /** An unsigned decimal integer, trimmed of OWS; one beyond 64 bits saturates. */
    private static @Nullable Long parseUnsigned(String value) {
        String trimmed = trimOws(value);
        if (trimmed.isEmpty()) {
            return null;
        }
        for (int i = 0; i < trimmed.length(); i++) {
            char c = trimmed.charAt(i);
            if (c < '0' || c > '9') {
                return null;
            }
        }
        try {
            return Long.parseLong(trimmed);
        } catch (NumberFormatException overflow) {
            // All digits, so the only failure is overflow.
            return Long.MAX_VALUE;
        }
    }

    /** An RFC 9110 HTTP-date: IMF-fixdate, or the obsolete RFC 850 and asctime forms. */
    private static Optional<Instant> parseHttpDate(String value, Instant now) {
        DateTimeFormatter rfc850Formatter =
                new DateTimeFormatterBuilder()
                        .appendPattern("EEEE, dd-MMM-")
                        .appendValueReduced(
                                ChronoField.YEAR, 2, 2, now.atZone(ZoneOffset.UTC).getYear() - 49)
                        .appendPattern(" HH:mm:ss 'GMT'")
                        .toFormatter(Locale.US)
                        .withZone(ZoneOffset.UTC);
        for (DateTimeFormatter fmt :
                List.of(IMF_FIXDATE_FORMATTER, rfc850Formatter, ASCTIME_FORMATTER)) {
            try {
                return Optional.of(ZonedDateTime.parse(value, fmt).toInstant());
            } catch (DateTimeParseException ignored) {
                // Try the next RFC 9110 form.
            }
        }
        return Optional.empty();
    }
}
