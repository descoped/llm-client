package io.descoped.llm.client;

import io.descoped.llm.client.error.ProfileError;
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
import java.util.regex.Pattern;
import org.jspecify.annotations.Nullable;

/**
 * Validated, immutable, secret-free provider profile ({@code spec/v0.1.md} §2.3).
 */
public final class ProviderProfile {
    /** The Unicode White_Space property (spec §2.5). */
    private static final Pattern WHITE_SPACE = Pattern.compile("\\p{IsWhite_Space}");

    private static final Pattern WHITE_SPACE_EDGES =
            Pattern.compile("^\\p{IsWhite_Space}+|\\p{IsWhite_Space}+$");

    private static final Set<String> KNOWN_FIELDS =
            Set.of(
                    "id",
                    "kind",
                    "base_url",
                    "api_version",
                    "deployment",
                    "reasoning_field",
                    "serves",
                    "default_model",
                    "default_reasoning");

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

    private ProviderProfile(
            String id,
            ProviderKind kind,
            @Nullable String baseUrl,
            @Nullable String apiVersion,
            @Nullable String deployment,
            @Nullable ReasoningField reasoningField,
            List<String> serves,
            @Nullable String defaultModel,
            @Nullable ReasoningEffort defaultReasoning,
            boolean allowsAuthless) {
        this.id = id;
        this.kind = kind;
        this.baseUrl = baseUrl;
        this.apiVersion = apiVersion;
        this.deployment = deployment;
        this.reasoningField = reasoningField;
        this.serves = List.copyOf(serves);
        this.defaultModel = defaultModel;
        this.defaultReasoning = defaultReasoning;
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

        if (params.kind() != ProviderKind.OPENAI_COMPATIBLE) {
            if (params.apiVersion() != null) {
                throw new ProfileError.FieldNotHonoured("api_version", params.kind()).toException();
            }
            if (params.deployment() != null) {
                throw new ProfileError.FieldNotHonoured("deployment", params.kind()).toException();
            }
            if (params.reasoningField() != null) {
                throw new ProfileError.FieldNotHonoured("reasoning_field", params.kind())
                        .toException();
            }
        }

        String apiVersion = null;
        String deployment = null;
        if (params.apiVersion() != null && params.deployment() != null) {
            if (stripWhiteSpace(params.apiVersion()).isEmpty()
                    || stripWhiteSpace(params.deployment()).isEmpty()) {
                throw new ProfileError.InvalidAzureConfig(
                                "api_version and deployment must be non-empty")
                        .toException();
            }
            String trimmedDeployment = stripWhiteSpace(params.deployment());
            if (trimmedDeployment.equals(".") || trimmedDeployment.equals("..")) {
                throw new ProfileError.InvalidAzureConfig("deployment must not be '.' or '..'")
                        .toException();
            }
            if (params.reasoningField() != null) {
                throw new ProfileError.InvalidAzureConfig(
                                "reasoning_field cannot be set with the Azure fields")
                        .toException();
            }
            apiVersion = params.apiVersion();
            deployment = params.deployment();
        } else if (params.apiVersion() != null || params.deployment() != null) {
            throw new ProfileError.InvalidAzureConfig(
                            "api_version and deployment must both be set or both omitted")
                    .toException();
        }

        String normalizedBaseUrl = null;
        boolean loopback = false;
        if (params.baseUrl() != null) {
            ValidatedUrl validated = validateAndNormalizeBaseUrl(params.baseUrl());
            normalizedBaseUrl = validated.normalized();
            loopback = validated.loopback();
        } else if (params.kind() == ProviderKind.OPENAI_COMPATIBLE) {
            throw new ProfileError.MissingBaseUrl(params.id()).toException();
        }

        boolean allowsAuthless =
                params.kind() == ProviderKind.OPENAI_COMPATIBLE && loopback && apiVersion == null;

        return new ProviderProfile(
                params.id(),
                params.kind(),
                normalizedBaseUrl,
                apiVersion,
                deployment,
                params.reasoningField(),
                params.serves().stream().distinct().toList(),
                params.defaultModel(),
                params.defaultReasoning(),
                allowsAuthless);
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
        } catch (IllegalArgumentException ex) {
            throw new ProfileError.InvalidId("invalid kind").toException();
        }

        String baseUrl = optString(obj.get("base_url"), "base_url");
        String apiVersion = optString(obj.get("api_version"), "api_version");
        String deployment = optString(obj.get("deployment"), "deployment");
        String defaultModel = optString(obj.get("default_model"), "default_model");

        List<String> serves = List.of();
        JsonValue servesVal = obj.get("serves");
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

        ReasoningField reasoningField = null;
        JsonValue rfVal = obj.get("reasoning_field");
        if (rfVal != null && !rfVal.isNull()) {
            String rfStr =
                    rfVal.asString()
                            .orElseThrow(
                                    () ->
                                            new ProfileError.InvalidId(
                                                            "reasoning_field must be a string")
                                                    .toException());
            try {
                reasoningField = ReasoningField.fromWireValue(rfStr);
            } catch (IllegalArgumentException ex) {
                throw new ProfileError.InvalidId("invalid reasoning_field").toException();
            }
        }

        ReasoningEffort defaultReasoning = null;
        JsonValue drVal = obj.get("default_reasoning");
        if (drVal != null && !drVal.isNull()) {
            String drStr =
                    drVal.asString()
                            .orElseThrow(
                                    () ->
                                            new ProfileError.InvalidId(
                                                            "default_reasoning must be a string")
                                                    .toException());
            try {
                defaultReasoning = ReasoningEffort.fromWireValue(drStr);
            } catch (IllegalArgumentException ex) {
                throw new ProfileError.InvalidId("invalid default_reasoning").toException();
            }
        }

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
        b.put("base_url", baseUrl);
        b.put("api_version", apiVersion);
        b.put("deployment", deployment);
        b.put("reasoning_field", reasoningField == null ? null : reasoningField.wireValue());
        List<JsonValue> servesJson = new ArrayList<>(serves.size());
        for (String s : serves) {
            servesJson.add(JsonValue.of(s));
        }
        b.put("serves", JsonValue.array(servesJson));
        b.put("default_model", defaultModel);
        b.put("default_reasoning", defaultReasoning == null ? null : defaultReasoning.wireValue());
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

    /** {@code s} without surrounding Unicode White_Space (spec §2.5), unlike {@code trim}. */
    private static String stripWhiteSpace(String s) {
        return WHITE_SPACE_EDGES.matcher(s).replaceAll("");
    }

    private record ValidatedUrl(String normalized, boolean loopback) {}

    private static ValidatedUrl validateAndNormalizeBaseUrl(String raw) {
        if (raw.isEmpty()) {
            // Messages never echo raw: it may carry user:password@ userinfo.
            throw new ProfileError.InvalidBaseUrl("malformed URL").toException();
        }
        if (WHITE_SPACE.matcher(raw).find()) {
            throw new ProfileError.InvalidBaseUrl("base_url must not contain whitespace")
                    .toException();
        }
        if (raw.chars().anyMatch(c -> c < 0x20 || c == 0x7F)) {
            throw new ProfileError.InvalidBaseUrl("base_url must not contain control characters")
                    .toException();
        }
        // The authority is judged as written, so it must be what the request connects to (spec
        // §2.3): ASCII only, since an IDNA mapping would turn it into another host, and no '\' or
        // '%', which URL parsers read as a path delimiter or decode into the host.
        String writtenAuthority = writtenAuthority(raw);
        if (writtenAuthority.chars().anyMatch(c -> c > 0x7F)) {
            throw new ProfileError.InvalidBaseUrl(
                            "base_url host must be ASCII; write an internationalized host in its"
                                    + " IDNA form (xn--)")
                    .toException();
        }
        if (writtenAuthority.indexOf('\\') >= 0 || writtenAuthority.indexOf('%') >= 0) {
            throw new ProfileError.InvalidBaseUrl("base_url authority must not contain '\\' or '%'")
                    .toException();
        }
        URI uri;
        try {
            uri = new URI(raw);
        } catch (URISyntaxException ex) {
            throw new ProfileError.InvalidBaseUrl("malformed URL").toException();
        }
        String scheme = uri.getScheme();
        if (scheme == null) {
            throw new ProfileError.InvalidBaseUrl("base_url must have a scheme").toException();
        }
        String lowerScheme = scheme.toLowerCase(Locale.ROOT);
        if (uri.getRawUserInfo() != null) {
            throw new ProfileError.InvalidBaseUrl("base_url must not contain userinfo")
                    .toException();
        }
        if (uri.getRawQuery() != null || uri.getRawFragment() != null) {
            throw new ProfileError.InvalidBaseUrl("base_url must not contain query or fragment")
                    .toException();
        }
        String authority = uri.getRawAuthority();
        if (authority == null || authority.isEmpty() || authority.startsWith(":")) {
            throw new ProfileError.InvalidBaseUrl("base_url must have a host").toException();
        }
        if (authority.indexOf('@') >= 0) {
            throw new ProfileError.InvalidBaseUrl("base_url must not contain userinfo")
                    .toException();
        }
        if (!hasValidPortSuffix(authority)) {
            throw new ProfileError.InvalidBaseUrl("base_url has an invalid port").toException();
        }
        boolean loopback = isLoopbackAuthority(authority);
        switch (lowerScheme) {
            case "https" -> {}
            case "http" -> {
                if (!loopback) {
                    throw new ProfileError.InsecureBaseUrl(raw).toException();
                }
            }
            default ->
                    throw new ProfileError.InvalidBaseUrl("unsupported scheme '" + scheme + "'")
                            .toException();
        }
        // java.net.http sends only to a server-based authority; java.net.URI reads one it cannot
        // address (my_host.example.com, a..b, -a.com) as registry-based, with no host.
        if (uri.getHost() == null) {
            throw new ProfileError.InvalidBaseUrl("base_url host is not a valid server name")
                    .toException();
        }
        String url = raw;
        int end = url.length();
        while (end > 0 && url.charAt(end - 1) == '/') {
            end--;
        }
        return new ValidatedUrl(url.substring(0, end), loopback);
    }

    /** The authority of {@code raw} as written: between {@code ://} and the first /, ? or #. */
    private static String writtenAuthority(String raw) {
        int start = raw.indexOf("://");
        if (start < 0) {
            return "";
        }
        String rest = raw.substring(start + 3);
        int end = rest.length();
        for (int i = 0; i < rest.length(); i++) {
            char c = rest.charAt(i);
            if (c == '/' || c == '?' || c == '#') {
                end = i;
                break;
            }
        }
        return rest.substring(0, end);
    }

    /**
     * The text after the host must be empty or {@code :} and up to five digits (at most 65535). The
     * other languages' parsers refuse a malformed port, and {@code java.net.URI} would otherwise
     * accept {@code example.com:abc} as a registry-based authority.
     */
    private static boolean hasValidPortSuffix(String authority) {
        int hostEnd = authority.startsWith("[") ? authority.indexOf(']') + 1 : authority.indexOf(':');
        if (hostEnd <= 0 || hostEnd >= authority.length()) {
            return hostEnd != 0;
        }
        String rest = authority.substring(hostEnd);
        if (rest.charAt(0) != ':') {
            return false;
        }
        String port = rest.substring(1);
        return port.isEmpty()
                || (port.length() <= 5
                        && port.chars().allMatch(c -> c >= '0' && c <= '9')
                        && Integer.parseInt(port) <= 65535);
    }

    /**
     * Exact loopback hosts only (spec section 2.1), judged on the host as written: {@code
     * localhost} (case-insensitive), {@code 127.0.0.1} and {@code [::1]}. The parser's normal forms
     * ({@code 127.1}, {@code 2130706433}, {@code 0x7f.0.0.1}, {@code [0:0:0:0:0:0:0:1]}) are
     * refused.
     */
    private static boolean isLoopbackAuthority(String authority) {
        String host =
                authority.startsWith("[")
                        ? authority.substring(0, authority.indexOf(']') + 1)
                        : authority.split(":", -1)[0];
        return host.equalsIgnoreCase("localhost") || host.equals("127.0.0.1") || host.equals("[::1]");
    }

    private static boolean isValidIdentifier(String s) {
        if (s == null || s.isEmpty() || s.length() > 64) {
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
