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

/**
 * Validated, immutable, secret-free provider profile ({@code spec/v0.1.md} §2.3).
 */
public final class ProviderProfile {
    private static final Set<String> KNOWN_FIELDS =
            Set.of(
                    "id",
                    "kind",
                    "credential_ref",
                    "base_url",
                    "api_version",
                    "deployment",
                    "serves",
                    "default_model",
                    "default_reasoning");

    private final String id;
    private final ProviderKind kind;
    private final CredentialRef credentialRef;
    private final String baseUrl;
    private final String apiVersion;
    private final String deployment;
    private final List<String> serves;
    private final String defaultModel;
    private final ReasoningEffort defaultReasoning;

    private ProviderProfile(
            String id,
            ProviderKind kind,
            CredentialRef credentialRef,
            String baseUrl,
            String apiVersion,
            String deployment,
            List<String> serves,
            String defaultModel,
            ReasoningEffort defaultReasoning) {
        this.id = id;
        this.kind = kind;
        this.credentialRef = credentialRef;
        this.baseUrl = baseUrl;
        this.apiVersion = apiVersion;
        this.deployment = deployment;
        this.serves = List.copyOf(serves);
        this.defaultModel = defaultModel;
        this.defaultReasoning = defaultReasoning;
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
        if (params.id() == null || !CredentialRef.isValidIdentifier(params.id())) {
            throw new ProfileError.InvalidId(
                            "id '"
                                    + params.id()
                                    + "' must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
                    .toException();
        }
        if (params.kind() == null) {
            throw new ProfileError.InvalidId("missing field 'kind'").toException();
        }

        CredentialRef credRef = null;
        if (params.credentialRef() != null) {
            try {
                credRef = new CredentialRef(params.credentialRef());
            } catch (IllegalArgumentException ex) {
                throw new ProfileError.InvalidCredentialRef(ex.getMessage()).toException();
            }
        }

        if (params.kind() != ProviderKind.OPENAI_COMPATIBLE) {
            if (params.apiVersion() != null) {
                throw new ProfileError.FieldNotHonoured("api_version", params.kind()).toException();
            }
            if (params.deployment() != null) {
                throw new ProfileError.FieldNotHonoured("deployment", params.kind()).toException();
            }
        }

        String apiVersion = null;
        String deployment = null;
        if (params.apiVersion() != null && params.deployment() != null) {
            if (params.apiVersion().trim().isEmpty() || params.deployment().trim().isEmpty()) {
                throw new ProfileError.InvalidAzureConfig(
                                "api_version and deployment must be non-empty")
                        .toException();
            }
            String trimmedDeployment = params.deployment().trim();
            if (trimmedDeployment.equals(".") || trimmedDeployment.equals("..")) {
                throw new ProfileError.InvalidAzureConfig("deployment must not be '.' or '..'")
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
        if (credRef == null && !allowsAuthless) {
            throw new ProfileError.MissingCredentialRef(params.id()).toException();
        }

        return new ProviderProfile(
                params.id(),
                params.kind(),
                credRef,
                normalizedBaseUrl,
                apiVersion,
                deployment,
                params.serves(),
                params.defaultModel(),
                params.defaultReasoning());
    }

    /**
     * Strictly parses a {@link ProviderProfile} from a plain {@link Map}, refusing unknown keys.
     *
     * @param map plain parameter map
     * @return validated immutable profile
     */
    public static ProviderProfile fromMap(Map<String, ?> map) {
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
            throw new ProfileError.InvalidId("invalid kind: " + ex.getMessage()).toException();
        }

        String credentialRef = optString(obj.get("credential_ref"), "credential_ref");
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
                throw new ProfileError.InvalidId(
                                "invalid default_reasoning: " + ex.getMessage())
                        .toException();
            }
        }

        return of(
                new ProviderProfileParams(
                        id,
                        kind,
                        credentialRef,
                        baseUrl,
                        apiVersion,
                        deployment,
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
        b.put("credential_ref", credentialRef == null ? null : credentialRef.value());
        b.put("base_url", baseUrl);
        b.put("api_version", apiVersion);
        b.put("deployment", deployment);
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
     * Returns the optional credential reference.
     *
     * @return optional credential reference
     */
    public Optional<CredentialRef> credentialRef() {
        return Optional.ofNullable(credentialRef);
    }

    /**
     * Returns the optional normalized base URL (trailing slashes stripped).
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

    private static String optString(JsonValue val, String field) {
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

    private record ValidatedUrl(String normalized, boolean loopback) {}

    private static ValidatedUrl validateAndNormalizeBaseUrl(String raw) {
        if (raw.isEmpty() || !raw.equals(raw.trim())) {
            throw new ProfileError.InvalidBaseUrl("malformed URL '" + raw + "'").toException();
        }
        URI uri;
        try {
            uri = new URI(raw);
        } catch (URISyntaxException ex) {
            throw new ProfileError.InvalidBaseUrl(
                            "malformed URL '" + raw + "': " + ex.getMessage())
                    .toException();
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
        int end = raw.length();
        while (end > 0 && raw.charAt(end - 1) == '/') {
            end--;
        }
        return new ValidatedUrl(raw.substring(0, end), loopback);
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
                && Objects.equals(credentialRef, other.credentialRef)
                && Objects.equals(baseUrl, other.baseUrl)
                && Objects.equals(apiVersion, other.apiVersion)
                && Objects.equals(deployment, other.deployment)
                && Objects.equals(serves, other.serves)
                && Objects.equals(defaultModel, other.defaultModel)
                && defaultReasoning == other.defaultReasoning;
    }

    @Override
    public int hashCode() {
        return Objects.hash(
                id,
                kind,
                credentialRef,
                baseUrl,
                apiVersion,
                deployment,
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
