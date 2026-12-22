package io.descoped.llm.client;

import io.descoped.llm.client.error.ProfileError;
import io.descoped.llm.client.error.ProfileException;
import io.descoped.llm.client.json.JsonValue;
import java.net.URI;
import java.net.URISyntaxException;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.function.Function;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.jspecify.annotations.Nullable;

/**
 * Validated, immutable, secret-free provider profile ({@code spec/v0.3.md} §2.3).
 */
public final class ProviderProfile {
    /** The Unicode White_Space property (spec §2.5). */
    private static final Pattern WHITE_SPACE = Pattern.compile("\\p{IsWhite_Space}");

    private static final String BASE_URL_KEY = "base_url";
    private static final String API_VERSION_KEY = "api_version";
    private static final String DEPLOYMENT_KEY = "deployment";
    private static final String REASONING_FIELD_KEY = "reasoning_field";
    private static final String SERVES_KEY = "serves";
    private static final String DEFAULT_MODEL_KEY = "default_model";
    private static final String DEFAULT_REASONING_KEY = "default_reasoning";

    private static final Set<String> KNOWN_FIELDS =
            Set.of(
                    "id",
                    "kind",
                    BASE_URL_KEY,
                    API_VERSION_KEY,
                    DEPLOYMENT_KEY,
                    REASONING_FIELD_KEY,
                    SERVES_KEY,
                    DEFAULT_MODEL_KEY,
                    DEFAULT_REASONING_KEY);

    private final String id;
    private final ProviderKind kind;
    private final boolean allowsAuthless;
    private final @Nullable String baseUrl;
    private final @Nullable String apiVersion;
    private final @Nullable String deployment;
    private final @Nullable ReasoningField reasoningField;
    private final List<String> serves;
    private final @Nullable String defaultModel;
    private final @Nullable ReasoningEffort defaultReasoning;

    /** A profile of {@code params}, which {@link #of} has validated. */
    private ProviderProfile(
            ProviderProfileParams params, @Nullable String baseUrl, boolean allowsAuthless) {
        this.id = params.id();
        this.kind = params.kind();
        this.baseUrl = baseUrl;
        this.apiVersion = params.apiVersion();
        this.deployment = params.deployment();
        this.reasoningField = params.reasoningField();
        this.serves = params.serves().stream().distinct().toList();
        this.defaultModel = params.defaultModel();
        this.defaultReasoning = params.defaultReasoning();
        this.allowsAuthless = allowsAuthless;
    }

    /**
     * Constructs and validates a {@link ProviderProfile} from typed parameters.
     *
     * @param params profile parameters
     * @return validated immutable profile
     * @throws io.descoped.llm.client.error.ProfileException if validation fails
     */
    public static ProviderProfile of(ProviderProfileParams params) {
        Objects.requireNonNull(params, "params");
        if (params.id() == null || !isValidIdentifier(params.id())) {
            throw new ProfileError.InvalidId("id must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
                    .toException();
        }
        if (params.kind() == null) {
            throw new ProfileError.InvalidId("missing field 'kind'").toException();
        }

        requireHonouredFields(params);
        requireAzurePair(params);

        String baseUrl = params.baseUrl();
        String normalizedBaseUrl = null;
        boolean loopback = false;
        if (baseUrl != null) {
            ValidatedUrl validated = validateAndNormalizeBaseUrl(baseUrl);
            normalizedBaseUrl = validated.normalized();
            loopback = validated.loopback();
        } else if (params.kind() == ProviderKind.OPENAI_COMPATIBLE) {
            throw new ProfileError.MissingBaseUrl(params.id()).toException();
        }

        // A local server often runs without a key (spec §2.2).
        boolean allowsAuthless =
                switch (params.kind()) {
                    case OPENAI_COMPATIBLE -> loopback && params.apiVersion() == null;
                    case SYSTEM_ONE -> loopback;
                    case OPENAI, GEMINI, ANTHROPIC, OPENROUTER -> false;
                };
        return new ProviderProfile(params, normalizedBaseUrl, allowsAuthless);
    }

    /** The Azure fields and {@code reasoning_field} are honoured by {@code openai_compatible} only. */
    private static void requireHonouredFields(ProviderProfileParams params) {
        if (params.kind() == ProviderKind.OPENAI_COMPATIBLE) {
            return;
        }
        if (params.apiVersion() != null) {
            throw new ProfileError.FieldNotHonoured(API_VERSION_KEY, params.kind()).toException();
        }
        if (params.deployment() != null) {
            throw new ProfileError.FieldNotHonoured(DEPLOYMENT_KEY, params.kind()).toException();
        }
        if (params.reasoningField() != null) {
            throw new ProfileError.FieldNotHonoured(REASONING_FIELD_KEY, params.kind())
                    .toException();
        }
    }

    /**
     * Azure takes {@code api_version} and {@code deployment} together, both non-empty, a deployment
     * that is no dot segment, and no {@code reasoning_field}.
     */
    private static void requireAzurePair(ProviderProfileParams params) {
        String apiVersion = params.apiVersion();
        String deployment = params.deployment();
        if (apiVersion == null && deployment == null) {
            return;
        }
        if (apiVersion == null || deployment == null) {
            throw new ProfileError.InvalidAzureConfig(
                            "api_version and deployment must both be set or both omitted")
                    .toException();
        }
        String trimmedDeployment = stripWhiteSpace(deployment);
        if (stripWhiteSpace(apiVersion).isEmpty() || trimmedDeployment.isEmpty()) {
            throw new ProfileError.InvalidAzureConfig("api_version and deployment must be non-empty")
                    .toException();
        }
        if (trimmedDeployment.equals(".") || trimmedDeployment.equals("..")) {
            throw new ProfileError.InvalidAzureConfig("deployment must not be '.' or '..'")
                    .toException();
        }
        if (params.reasoningField() != null) {
            throw new ProfileError.InvalidAzureConfig(
                            "reasoning_field cannot be set with the Azure fields")
                    .toException();
        }
    }

    /**
     * Strictly parses a {@link ProviderProfile} from a plain {@link Map}, refusing unknown keys.
     *
     * @param map plain parameter map
     * @return validated immutable profile
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    public static ProviderProfile fromMap(Map<String, ? extends @Nullable Object> map) {
        Objects.requireNonNull(map, "map");
        return fromJson(JsonValue.fromJava(map));
    }

    /**
     * Strictly parses a {@link ProviderProfile} from a {@link JsonValue}, refusing unknown keys.
     *
     * @param value JSON object value
     * @return validated immutable profile
     * @throws io.descoped.llm.client.error.ProfileException if invalid or unknown fields present
     */
    public static ProviderProfile fromJson(JsonValue value) {
        Objects.requireNonNull(value, "value");
        JsonValue.JsonObject obj =
                value.asObject()
                        .orElseThrow(
                                () ->
                                        new ProfileError.InvalidId("profile must be a JSON object")
                                                .toException());
        for (String key : obj.fields().keySet()) {
            if (!KNOWN_FIELDS.contains(key)) {
                throw new ProfileError.UnknownField(key).toException();
            }
        }

        String id =
                obj.getString("id")
                        .orElseThrow(
                                () ->
                                        new ProfileError.InvalidId("missing string field 'id'")
                                                .toException());
        String kindStr =
                obj.getString("kind")
                        .orElseThrow(
                                () ->
                                        new ProfileError.InvalidId("missing string field 'kind'")
                                                .toException());
        ProviderKind kind;
        try {
            kind = ProviderKind.fromWireValue(kindStr);
        } catch (IllegalArgumentException _) {
            throw new ProfileError.InvalidId("invalid kind").toException();
        }

        String baseUrl = optString(obj.get(BASE_URL_KEY), BASE_URL_KEY);
        String apiVersion = optString(obj.get(API_VERSION_KEY), API_VERSION_KEY);
        String deployment = optString(obj.get(DEPLOYMENT_KEY), DEPLOYMENT_KEY);
        String defaultModel = optString(obj.get(DEFAULT_MODEL_KEY), DEFAULT_MODEL_KEY);

        List<String> serves = List.of();
        JsonValue servesVal = obj.get(SERVES_KEY);
        if (servesVal != null && !servesVal.isNull()) {
            JsonValue.JsonArray arr =
                    servesVal
                            .asArray()
                            .orElseThrow(
                                    () ->
                                            new ProfileError.InvalidId(
                                                            "serves must be an array of strings")
                                                    .toException());
            List<String> out = new ArrayList<>(arr.size());
            for (JsonValue item : arr.elements()) {
                out.add(
                        item.asString()
                                .orElseThrow(
                                        () ->
                                                new ProfileError.InvalidId(
                                                                "serves entries must be strings")
                                                        .toException()));
            }
            serves = out;
        }

        ReasoningField reasoningField =
                optionalWireValue(obj, REASONING_FIELD_KEY, ReasoningField::fromWireValue);
        ReasoningEffort defaultReasoning =
                optionalWireValue(obj, DEFAULT_REASONING_KEY, ReasoningEffort::fromWireValue);

        return of(
                new ProviderProfileParams(
                        id,
                        kind,
                        baseUrl,
                        apiVersion,
                        deployment,
                        reasoningField,
                        serves,
                        defaultModel,
                        defaultReasoning));
    }

    /**
     * Serializes this secret-free profile into its normalized {@link JsonValue.JsonObject}.
     *
     * @return JSON representation
     */
    public JsonValue.JsonObject toJson() {
        JsonValue.JsonObject.Builder b = JsonValue.objectBuilder();
        b.put("id", id);
        b.put("kind", kind.wireValue());
        b.put(BASE_URL_KEY, baseUrl);
        b.put(API_VERSION_KEY, apiVersion);
        b.put(DEPLOYMENT_KEY, deployment);
        b.put(REASONING_FIELD_KEY, reasoningField == null ? null : reasoningField.wireValue());
        List<JsonValue> servesJson = new ArrayList<>(serves.size());
        for (String s : serves) {
            servesJson.add(JsonValue.of(s));
        }
        b.put(SERVES_KEY, JsonValue.array(servesJson));
        b.put(DEFAULT_MODEL_KEY, defaultModel);
        b.put(
                DEFAULT_REASONING_KEY,
                defaultReasoning == null ? null : defaultReasoning.wireValue());
        return b.build();
    }

    /**
     * Returns the profile identifier.
     *
     * @return profile ID
     */
    public String id() {
        return id;
    }

    /**
     * Returns the provider kind.
     *
     * @return provider kind
     */
    public ProviderKind kind() {
        return kind;
    }

    /**
     * Returns whether a provider may be built without a credential: loopback
     * {@code openai_compatible} only.
     *
     * @return {@code true} if the credential may be omitted
     */
    public boolean allowsAuthless() {
        return allowsAuthless;
    }

    /**
     * Returns the optional normalized base URL (trailing slashes stripped, otherwise as written). Its
     * host is ASCII: an internationalized host is written in its IDNA ASCII form ({@code xn--}).
     *
     * @return optional base URL
     */
    public Optional<String> baseUrl() {
        return Optional.ofNullable(baseUrl);
    }

    /**
     * Returns the optional Azure API version.
     *
     * @return optional Azure API version
     */
    public Optional<String> apiVersion() {
        return Optional.ofNullable(apiVersion);
    }

    /**
     * Returns the optional Azure deployment name.
     *
     * @return optional Azure deployment name
     */
    public Optional<String> deployment() {
        return Optional.ofNullable(deployment);
    }

    /**
     * Returns the optional assistant message field in which the server takes its reasoning text
     * back. Without one, no reasoning is sent back.
     *
     * @return optional reasoning field
     */
    public Optional<ReasoningField> reasoningField() {
        return Optional.ofNullable(reasoningField);
    }

    /**
     * Returns whether this profile is configured for Azure OpenAI.
     *
     * @return {@code true} if both {@code api_version} and {@code deployment} are set
     */
    public boolean isAzure() {
        return apiVersion != null && deployment != null;
    }

    /**
     * Returns the immutable list of explicit canonical model IDs served by this profile.
     *
     * @return served models (empty = wildcard)
     */
    public List<String> serves() {
        return serves;
    }

    /**
     * Returns the optional convenience default model ID.
     *
     * @return optional default model
     */
    public Optional<String> defaultModel() {
        return Optional.ofNullable(defaultModel);
    }

    /**
     * Returns the optional convenience default reasoning effort.
     *
     * @return optional default reasoning effort
     */
    public Optional<ReasoningEffort> defaultReasoning() {
        return Optional.ofNullable(defaultReasoning);
    }

    private static @Nullable String optString(@Nullable JsonValue val, String field) {
        if (val == null || val.isNull()) {
            return null;
        }
        return val.asString()
                .orElseThrow(
                        () ->
                                new ProfileError.InvalidId(
                                                "field '" + field + "' must be a string")
                                        .toException());
    }

    /** The optional string field {@code field}, read as a wire value with {@code parse}. */
    private static <T> @Nullable T optionalWireValue(
            JsonValue.JsonObject obj, String field, Function<String, T> parse) {
        JsonValue value = obj.get(field);
        if (value == null || value.isNull()) {
            return null;
        }
        String raw =
                value.asString()
                        .orElseThrow(
                                () ->
                                        new ProfileError.InvalidId(field + " must be a string")
                                                .toException());
        try {
            return parse.apply(raw);
        } catch (IllegalArgumentException _) {
            throw new ProfileError.InvalidId("invalid " + field).toException();
        }
    }

    /**
     * {@code s} without surrounding Unicode White_Space (spec §2.5), unlike {@code trim}. Found one
     * character at a time from each end, so a long inner run costs one pass; every White_Space code
     * point is a single UTF-16 unit.
     */
    private static String stripWhiteSpace(String s) {
        Matcher whiteSpace = WHITE_SPACE.matcher(s);
        int start = 0;
        while (start < s.length() && whiteSpace.region(start, start + 1).lookingAt()) {
            start++;
        }
        int end = s.length();
        while (end > start && whiteSpace.region(end - 1, end).lookingAt()) {
            end--;
        }
        return s.substring(start, end);
    }

    private record ValidatedUrl(String normalized, boolean loopback) {}

    private static ProfileException invalidBaseUrl(String detail) {
        return new ProfileError.InvalidBaseUrl(detail).toException();
    }

    private static final Pattern SCHEME = Pattern.compile("[A-Za-z][A-Za-z0-9+.-]*");

    /** Up to the first {@code /}, {@code ?} or {@code #}. */
    private static final Pattern AUTHORITY = Pattern.compile("[^/?#]*");

    /** A host, an IPv6 one with its brackets, and the port after it, if any. */
    private static final Pattern HOST_AND_PORT =
            Pattern.compile("(\\[[^\\]]*\\]|[^:\\[][^:]*)(?::([0-9]*))?");

    private static final Pattern PORT = Pattern.compile("0*[1-9][0-9]{0,4}");

    /** The longest label and host name DNS carries (RFC 1035 section 2.3.4). */
    private static final int MAX_LABEL = 63;

    private static final int MAX_NAME = 253;

    private static final Pattern LABEL =
            Pattern.compile("[A-Za-z0-9_](?:[A-Za-z0-9_-]*[A-Za-z0-9_])?");

    /**
     * The last label of a host that URL parsers read as an IPv4 address (WHATWG URL, "ends in a
     * number").
     */
    private static final Pattern NUMBER = Pattern.compile("[0-9]+|0[xX][0-9A-Fa-f]*");

    private static final Pattern IPV4 =
            Pattern.compile("(?:(?:25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])(?:\\.(?!$)|$)){4}");

    /** What an RFC 3986 path has no place for, a {@code %} without two hexadecimal digits included. */
    private static final Pattern NOT_IN_PATH =
            Pattern.compile("[^A-Za-z0-9._~!$&'()*+,;=:@/%-]|%(?![0-9A-Fa-f]{2})");

    /**
     * Checks a base URL as written (spec §2.3), so what is judged is what the request goes to, and
     * every language refuses the same ones. No message but {@code insecure_base_url}'s echoes
     * {@code raw}: it may carry user:password@ userinfo.
     */
    private static ValidatedUrl validateAndNormalizeBaseUrl(String raw) {
        if (WHITE_SPACE.matcher(raw).find()) {
            throw invalidBaseUrl("base_url must not contain whitespace");
        }
        if (raw.chars().anyMatch(c -> c < 0x20 || c == 0x7F)) {
            throw invalidBaseUrl("base_url must not contain control characters");
        }
        // The scheme must be followed directly by "//": the authority judged below is then the one
        // the request connects to (http:evil.example/://localhost is refused).
        int schemeEnd = raw.indexOf("://");
        if (schemeEnd < 0 || !SCHEME.matcher(raw.substring(0, schemeEnd)).matches()) {
            throw invalidBaseUrl("base_url must be an absolute URL with scheme://authority");
        }
        String scheme = raw.substring(0, schemeEnd);
        String afterScheme = raw.substring(schemeEnd + 3);
        Matcher written = AUTHORITY.matcher(afterScheme);
        String authority = written.lookingAt() ? written.group() : "";
        String path = afterScheme.substring(authority.length());
        // ASCII only (an IDNA mapping would turn it into another host), and no '\' (read as a path
        // delimiter) or '%' (decoded into the host).
        if (authority.chars().anyMatch(c -> c > 0x7F)) {
            throw invalidBaseUrl(
                    "base_url host must be ASCII; write an internationalized host in its IDNA form"
                            + " (xn--)");
        }
        if (authority.indexOf('\\') >= 0 || authority.indexOf('%') >= 0) {
            throw invalidBaseUrl("base_url authority must not contain '\\' or '%'");
        }
        if (authority.indexOf('@') >= 0) {
            throw invalidBaseUrl("base_url must not contain userinfo");
        }
        if (path.indexOf('?') >= 0 || path.indexOf('#') >= 0) {
            throw invalidBaseUrl("base_url must not contain query or fragment");
        }
        String host = hostOf(authority);
        boolean loopback = isLoopbackHost(host);
        switch (scheme.toLowerCase(Locale.ROOT)) {
            case "https" -> {
                // TLS reaches any host.
            }
            case "http" -> {
                if (!loopback) {
                    throw new ProfileError.InsecureBaseUrl(raw).toException();
                }
            }
            default -> throw invalidBaseUrl("unsupported scheme '" + scheme + "'");
        }
        if (!isHost(host)) {
            throw invalidBaseUrl("base_url host is not a valid host name");
        }
        if (NOT_IN_PATH.matcher(path).find()) {
            throw invalidBaseUrl("base_url path must be percent-encoded (RFC 3986)");
        }
        // java.net.http sends only to a server-based authority; java.net.URI reads one it cannot
        // address (my_host.example.com, api.1st) as registry-based, with no host.
        try {
            if (new URI(raw).getHost() == null) {
                throw invalidBaseUrl("java.net.URI cannot address the host of base_url");
            }
        } catch (URISyntaxException _) {
            throw invalidBaseUrl("malformed URL");
        }
        int end = raw.length();
        while (raw.charAt(end - 1) == '/') {
            end--;
        }
        return new ValidatedUrl(raw.substring(0, end), loopback);
    }

    /**
     * The host of an authority without userinfo, as written. An empty port is the scheme's own (RFC
     * 3986 §3.2.3); port 0 is reserved (RFC 6335 §6).
     */
    private static String hostOf(String authority) {
        Matcher parts = HOST_AND_PORT.matcher(authority);
        if (!parts.matches()) {
            throw invalidBaseUrl("base_url must have a host and, after it, at most a port");
        }
        String port = parts.group(2);
        if (port != null
                && !port.isEmpty()
                && !(PORT.matcher(port).matches() && Long.parseLong(port) <= 65535)) {
            throw invalidBaseUrl("base_url port must be a number from 1 to 65535");
        }
        return parts.group(1);
    }

    /**
     * Exact loopback hosts only (spec §2.3), judged on the host as written: {@code localhost}
     * (case-insensitive), {@code 127.0.0.1} and {@code [::1]}, and no other spelling of them.
     */
    private static boolean isLoopbackHost(String host) {
        return host.equalsIgnoreCase("localhost") || host.equals("127.0.0.1") || host.equals("[::1]");
    }

    /**
     * Whether {@code host} is in brackets (an IPv6 address, which {@code java.net.URI} checks), an
     * IPv4 address, or a name (spec §2.3): labels of letters, digits, {@code -} and {@code _}, with
     * no {@code -} at either end, and one trailing dot allowed.
     */
    private static boolean isHost(String host) {
        if (host.startsWith("[")) {
            // java.net.URI takes a leading zero in an IPv4 tail.
            String tail = host.substring(host.lastIndexOf(':') + 1, host.length() - 1);
            return tail.indexOf('.') < 0 || IPV4.matcher(tail).matches();
        }
        String name = host.endsWith(".") ? host.substring(0, host.length() - 1) : host;
        List<String> labels = List.of(name.split("\\.", -1));
        if (NUMBER.matcher(labels.getLast()).matches()) {
            return IPV4.matcher(host).matches();
        }
        return name.length() <= MAX_NAME
                && labels.stream()
                        .allMatch(
                                label ->
                                        label.length() <= MAX_LABEL
                                                && LABEL.matcher(label).matches()
                                                && Punycode.isAsciiOrPunycode(label));
    }

    private static boolean isValidIdentifier(String s) {
        if (s.isEmpty() || s.length() > 64) {
            return false;
        }
        if (!isAsciiAlphanumeric(s.charAt(0))) {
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
    public boolean equals(Object o) {
        if (this == o) {
            return true;
        }
        if (!(o instanceof ProviderProfile other)) {
            return false;
        }
        return Objects.equals(id, other.id)
                && kind == other.kind
                && Objects.equals(baseUrl, other.baseUrl)
                && Objects.equals(apiVersion, other.apiVersion)
                && Objects.equals(deployment, other.deployment)
                && reasoningField == other.reasoningField
                && Objects.equals(serves, other.serves)
                && Objects.equals(defaultModel, other.defaultModel)
                && defaultReasoning == other.defaultReasoning;
    }

    @Override
    public int hashCode() {
        return Objects.hash(
                id,
                kind,
                baseUrl,
                apiVersion,
                deployment,
                reasoningField,
                serves,
                defaultModel,
                defaultReasoning);
    }

    @Override
    public String toString() {
        return "ProviderProfile[id="
                + id
                + ", kind="
                + kind.wireValue()
                + ", baseUrl="
                + baseUrl
                + "]";
    }
}
