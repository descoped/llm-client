package io.descoped.llm.client.egress;

import java.time.Duration;
import java.time.Instant;
import java.time.ZoneOffset;
import java.time.ZonedDateTime;
import java.time.format.DateTimeFormatter;
import java.time.format.DateTimeFormatterBuilder;
import java.time.format.DateTimeParseException;
import java.time.temporal.ChronoField;
import java.util.Locale;
import java.util.Objects;
import java.util.Optional;
import org.jspecify.annotations.Nullable;

/**
 * Deterministic {@code 429}-only retry delay calculations ({@code spec/v0.1.md} §6.2).
 */
public final class RetryPolicy {
    private static final DateTimeFormatter IMF_FIXDATE_FORMATTER =
            DateTimeFormatter.ofPattern("EEE, dd MMM yyyy HH:mm:ss 'GMT'", Locale.US)
                    .withZone(ZoneOffset.UTC);
    private static final DateTimeFormatter ASCTIME_FORMATTER =
            DateTimeFormatter.ofPattern("EEE MMM ppd HH:mm:ss yyyy", Locale.US)
                    .withZone(ZoneOffset.UTC);

    private RetryPolicy() {}

    /**
     * Computes deterministic exponential backoff: {@code min(base * 2^attempt, ceiling)} with zero
     * jitter ({@code spec/v0.1.md} §6.2).
     *
     * @param attempt zero-based retry attempt index
     * @param base base delay duration
     * @param ceiling maximum backoff ceiling
     * @return computed backoff duration
     */
    public static Duration exponentialBackoff(int attempt, Duration base, Duration ceiling) {
        Objects.requireNonNull(base, "base");
        Objects.requireNonNull(ceiling, "ceiling");
        if (attempt < 0) {
            throw new IllegalArgumentException("attempt must be >= 0");
        }
        if (base.isZero() || base.isNegative() || ceiling.isZero() || ceiling.isNegative()) {
            return Duration.ZERO;
        }
        int shift = Math.min(attempt, 62);
        Duration scaled = base;
        for (int i = 0; i < shift; i++) {
            if (scaled.compareTo(ceiling) >= 0) {
                return ceiling;
            }
            scaled = scaled.multipliedBy(2);
        }
        return scaled.compareTo(ceiling) > 0 ? ceiling : scaled;
    }

    /**
     * Parses a {@code Retry-After} header value as trimmed unsigned integer delta-seconds or RFC
     * 9110 HTTP-date, capped at {@code maxRetryAfter}. Past HTTP-dates return
     * {@code Optional.of(Duration.ZERO)}. Invalid values return {@link Optional#empty()}.
     *
     * @param headerValue raw {@code Retry-After} header string
     * @param now current wall-clock instant
     * @param maxRetryAfter maximum delay cap
     * @return optional parsed delay
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static Optional<Duration> parseRetryAfter(
            @Nullable String headerValue, Instant now, Duration maxRetryAfter) {
        Objects.requireNonNull(now, "now");
        Objects.requireNonNull(maxRetryAfter, "maxRetryAfter");
        if (headerValue == null) {
            return Optional.empty();
        }
        // Only ASCII space and tab are trimmed (RFC 9110 OWS), never other whitespace.
        int start = 0;
        int end = headerValue.length();
        while (start < end && (headerValue.charAt(start) == ' ' || headerValue.charAt(start) == '\t')) {
            start++;
        }
        while (end > start
                && (headerValue.charAt(end - 1) == ' ' || headerValue.charAt(end - 1) == '\t')) {
            end--;
        }
        String trimmed = headerValue.substring(start, end);
        if (trimmed.isEmpty()) {
            return Optional.empty();
        }
        if (isAllAsciiDigits(trimmed)) {
            long secs;
            try {
                secs = Long.parseLong(trimmed);
            } catch (NumberFormatException ex) {
                // All digits, so the only failure is overflow: a huge delta-seconds is capped like any other.
                return Optional.of(maxRetryAfter);
            }
            Duration d = Duration.ofSeconds(secs);
            return Optional.of(d.compareTo(maxRetryAfter) > 0 ? maxRetryAfter : d);
        }
        DateTimeFormatter rfc850Formatter =
                new DateTimeFormatterBuilder()
                        .appendPattern("EEEE, dd-MMM-")
                        .appendValueReduced(
                                ChronoField.YEAR, 2, 2, now.atZone(ZoneOffset.UTC).getYear() - 49)
                        .appendPattern(" HH:mm:ss 'GMT'")
                        .toFormatter(Locale.US)
                        .withZone(ZoneOffset.UTC);
        for (DateTimeFormatter fmt :
                new DateTimeFormatter[] {
                    IMF_FIXDATE_FORMATTER, rfc850Formatter, ASCTIME_FORMATTER
                }) {
            try {
                Instant target = ZonedDateTime.parse(trimmed, fmt).toInstant();
                Duration delta = Duration.between(now, target);
                if (delta.isNegative()) {
                    return Optional.of(Duration.ZERO);
                }
                return Optional.of(delta.compareTo(maxRetryAfter) > 0 ? maxRetryAfter : delta);
            } catch (DateTimeParseException ignored) {
                // Try next RFC 9110 format.
            }
        }
        return Optional.empty();
    }

    private static boolean isAllAsciiDigits(String s) {
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c < '0' || c > '9') {
                return false;
            }
        }
        return true;
    }
}
