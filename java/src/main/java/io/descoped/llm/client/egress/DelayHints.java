package io.descoped.llm.client.egress;

import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.error.RateLimitReason;
import io.descoped.llm.client.internal.adapters.AdapterSupport;
import io.descoped.llm.client.json.JsonCodec;
import io.descoped.llm.client.json.JsonValue;
import java.time.DateTimeException;
import java.time.Duration;
import java.time.Instant;
import java.time.LocalDateTime;
import java.time.ZoneOffset;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;
import org.jspecify.annotations.Nullable;

/** The delay hint and rate-limit reason of a failed attempt ({@code spec/v0.3.md} §6.2.4). */
final class DelayHints {
    private static final List<String> MONTHS =
            List.of("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec");

    private static final String DAY_NAME = "(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)";
    private static final String MONTH = "(?<month>" + String.join("|", MONTHS) + ")";
    private static final String TIME = "(?<hour>[0-9]{2}):(?<minute>[0-9]{2}):(?<second>[0-9]{2})";

    /** The three forms of an RFC 9110 HTTP-date (section 5.6.7): IMF-fixdate, RFC 850 and asctime. */
    private static final List<Pattern> HTTP_DATE_FORMS =
            List.of(
                    Pattern.compile(
                            DAY_NAME + ", (?<day>[0-9]{2}) " + MONTH + " (?<year>[0-9]{4}) " + TIME + " GMT"),
                    Pattern.compile(
                            "(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day, (?<day>[0-9]{2})-"
                                    + MONTH
                                    + "-(?<year>[0-9]{2}) "
                                    + TIME
                                    + " GMT"),
                    Pattern.compile(
                            DAY_NAME + " " + MONTH + " (?<day>[ 0-9][0-9]) " + TIME + " (?<year>[0-9]{4})"));

    private static final String GEMINI_QUOTA_FAILURE = "type.googleapis.com/google.rpc.QuotaFailure";
    private static final String GEMINI_RETRY_INFO = "type.googleapis.com/google.rpc.RetryInfo";

    /** The largest protobuf {@code Duration}, in seconds. */
    private static final long MAX_PROTO_DURATION_SECONDS = 315_576_000_000L;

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
                                    .filter(AdapterSupport::isOpenAiQuotaCode)
                                    .isPresent();
                    case ANTHROPIC ->
                            errorObject(body)
                                    .flatMap(error -> error.getObject("details"))
                                    .flatMap(details -> details.getString("error_code"))
                                    .filter("enforced_spend_limit_reached"::equals)
                                    .isPresent();
                    case GEMINI -> errorObject(body).filter(DelayHints::geminiQuota).isPresent();
                    // No server of the System One protocol states a quota in its body.
                    case OPENROUTER, SYSTEM_ONE -> false;
                };
        return quota ? RateLimitReason.QUOTA : RateLimitReason.RATE;
    }

    static Optional<Duration> bodyDelayHint(ProviderKind kind, byte[] body, Instant now) {
        Objects.requireNonNull(kind, "kind");
        Objects.requireNonNull(body, "body");
        Objects.requireNonNull(now, "now");
        return switch (kind) {
            case GEMINI ->
                    errorObject(body)
                            .filter(error -> !geminiQuota(error))
                            .flatMap(error -> googleDetails(error, GEMINI_RETRY_INFO).findFirst())
                            .flatMap(retryInfo -> retryInfo.getString("retryDelay"))
                            .flatMap(DelayHints::parseProtoDuration);
            case OPENROUTER ->
                    errorObject(body)
                            .flatMap(error -> error.getObject("metadata"))
                            .filter(DelayHints::isMinuteLimit)
                            .flatMap(metadata -> metadata.getObject("headers"))
                            .flatMap(headers -> headers.getString("X-RateLimit-Reset"))
                            .map(DelayHints::parseUnsigned)
                            .filter(reset -> reset > now.toEpochMilli())
                            .map(reset -> Duration.ofMillis(reset - now.toEpochMilli()));
            case OPENAI, OPENAI_COMPATIBLE, ANTHROPIC, SYSTEM_ONE -> Optional.empty();
        };
    }

    /** Whether an OpenRouter {@code 429} is a limit that resets at the next full minute. */
    private static boolean isMinuteLimit(JsonValue.JsonObject metadata) {
        return metadata.getString("limit_source")
                .filter(
                        source ->
                                source.equals("openrouter_free_tier_per_minute")
                                        || source.equals("openrouter_new_account"))
                .isPresent();
    }

    private static Optional<JsonValue.JsonObject> errorObject(byte[] body) {
        try {
            return JsonCodec.parse(body).asObject().flatMap(root -> root.getObject("error"));
        } catch (IllegalArgumentException _) {
            // Not JSON: no hint in it.
            return Optional.empty();
        }
    }

    /** The entries of a Google error's {@code details[]} whose {@code @type} is {@code typeUrl}. */
    private static Stream<JsonValue.JsonObject> googleDetails(
            JsonValue.JsonObject error, String typeUrl) {
        return error.getArray("details").stream()
                .flatMap(details -> details.elements().stream())
                .flatMap(detail -> detail.asObject().stream())
                .filter(detail -> detail.getString("@type").filter(typeUrl::equals).isPresent());
    }

    /**
     * A Gemini {@code 429} is a quota when a {@code QuotaFailure} violation names the daily quota
     * ({@code quotaId} containing {@code PerDay}) or a quota of {@code "0"} for the model on the
     * caller's tier ({@code spec/v0.3.md} §6.2.4). The message text is never matched.
     */
    private static boolean geminiQuota(JsonValue.JsonObject error) {
        return googleDetails(error, GEMINI_QUOTA_FAILURE)
                .flatMap(failure -> failure.getArray("violations").stream())
                .flatMap(violations -> violations.elements().stream())
                .flatMap(violation -> violation.asObject().stream())
                .anyMatch(
                        violation ->
                                violation.getString("quotaId")
                                                .filter(id -> id.contains("PerDay"))
                                                .isPresent()
                                        || violation
                                                .getString("quotaValue")
                                                .filter("0"::equals)
                                                .isPresent());
    }

    /**
     * A protobuf JSON duration ({@code "39s"}, {@code "39.844676573s"}): whole seconds in ASCII
     * digits, an optional {@code .} and one to nine digits, then {@code s}; at most the protobuf
     * range. Rounded up to whole milliseconds.
     */
    private static Optional<Duration> parseProtoDuration(String text) {
        if (!text.endsWith("s")) {
            return Optional.empty();
        }
        String number = text.substring(0, text.length() - 1);
        int dot = number.indexOf('.');
        String whole = dot < 0 ? number : number.substring(0, dot);
        String fraction = dot < 0 ? null : number.substring(dot + 1);
        if (whole.isEmpty() || !asciiDigits(whole)) {
            return Optional.empty();
        }
        long seconds;
        try {
            seconds = Long.parseLong(whole);
        } catch (NumberFormatException _) {
            // All digits, so the only failure is overflow.
            return Optional.empty();
        }
        if (seconds > MAX_PROTO_DURATION_SECONDS) {
            return Optional.empty();
        }
        long nanos = 0;
        if (fraction != null) {
            if (fraction.isEmpty() || fraction.length() > 9 || !asciiDigits(fraction)) {
                return Optional.empty();
            }
            nanos = Long.parseLong(fraction + "0".repeat(9 - fraction.length()));
        }
        return Optional.of(Duration.ofMillis(seconds * 1000 + Math.ceilDiv(nanos, 1_000_000L)));
    }

    private static boolean asciiDigits(String text) {
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (c < '0' || c > '9') {
                return false;
            }
        }
        return true;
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
        } catch (NumberFormatException _) {
            // All digits, so the only failure is overflow.
            return Long.MAX_VALUE;
        }
    }

    /** An HTTP-date. The day name is not compared with the date ({@code spec/v0.3.md} §6.2.4). */
    private static Optional<Instant> parseHttpDate(String value, Instant now) {
        return HTTP_DATE_FORMS.stream()
                .map(form -> form.matcher(value))
                .filter(Matcher::matches)
                .findFirst()
                .flatMap(date -> toInstant(date, now));
    }

    private static Optional<Instant> toInstant(Matcher date, Instant now) {
        int year = Integer.parseInt(date.group("year"));
        if (date.group("year").length() == 2) {
            int latest = now.atZone(ZoneOffset.UTC).getYear() + 50;
            year = latest - (latest - year) % 100;
        }
        int second = Integer.parseInt(date.group("second"));
        if (year < 1900 || second > 60) {
            return Optional.empty();
        }
        try {
            return Optional.of(
                    LocalDateTime.of(
                                    year,
                                    MONTHS.indexOf(date.group("month")) + 1,
                                    Integer.parseInt(date.group("day").strip()),
                                    Integer.parseInt(date.group("hour")),
                                    Integer.parseInt(date.group("minute")))
                            .plusSeconds(second)
                            .toInstant(ZoneOffset.UTC));
        } catch (DateTimeException _) {
            // A day the month does not have, or a time the day does not have.
            return Optional.empty();
        }
    }
}
