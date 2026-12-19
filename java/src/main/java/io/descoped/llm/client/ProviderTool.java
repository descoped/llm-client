package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import java.util.List;
import java.util.Set;
import org.jspecify.annotations.Nullable;

/**
 * A tool the provider runs itself ({@code spec/v0.1.md} §2.4), closed. A provider refuses an option
 * it has no field for before anything is sent. Give allowed or blocked domains, not both.
 */
@SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
public sealed interface ProviderTool permits ProviderTool.WebSearch, ProviderTool.WebFetch {

    /**
     * Web search without options.
     *
     * @return web search tool
     */
    static WebSearch webSearch() {
        return new WebSearch(null, null, null, null);
    }

    /**
     * Web fetch without options.
     *
     * @return web fetch tool
     */
    static WebFetch webFetch() {
        return new WebFetch(null, null, null, null);
    }

    /**
     * Returns the most times the model may use the tool in one request.
     *
     * @return limit, or {@code null} for the provider's own
     */
    @Nullable Integer maxUses();

    /**
     * Returns the only domains the tool may read.
     *
     * @return domains, or {@code null} for no such limit
     */
    @Nullable List<String> allowedDomains();

    /**
     * Returns the domains the tool may not read.
     *
     * @return domains, or {@code null} for no such limit
     */
    @Nullable List<String> blockedDomains();

    /**
     * Returns the capability a provider must have for this tool.
     *
     * @return capability
     */
    default ProviderCapability capability() {
        return switch (this) {
            case WebSearch _ -> ProviderCapability.WEB_SEARCH;
            case WebFetch _ -> ProviderCapability.WEB_FETCH;
        };
    }

    /**
     * Serializes this tool to JSON (omitting absent options).
     *
     * @return JSON object
     */
    default JsonValue.JsonObject toJson() {
        JsonValue.JsonObject.Builder b =
                JsonValue.objectBuilder().put("kind", capability().wireValue());
        Integer uses = maxUses();
        if (uses != null) {
            b.put("max_uses", uses.longValue());
        }
        List<String> allowed = allowedDomains();
        if (allowed != null) {
            b.put("allowed_domains", JsonValue.fromJava(allowed));
        }
        List<String> blocked = blockedDomains();
        if (blocked != null) {
            b.put("blocked_domains", JsonValue.fromJava(blocked));
        }
        switch (this) {
            case WebSearch(_, _, _, var userLocation) -> {
                if (userLocation != null) {
                    b.put("user_location", userLocation.toJson());
                }
            }
            case WebFetch(_, _, _, var maxContentTokens) -> {
                if (maxContentTokens != null) {
                    b.put("max_content_tokens", maxContentTokens.longValue());
                }
            }
        }
        return b.build();
    }

    /**
     * Strictly parses a {@link ProviderTool} from JSON, refusing unknown fields.
     *
     * @param value JSON object
     * @return provider tool
     */
    static ProviderTool fromJson(JsonValue value) {
        String kind = value.asObject().flatMap(o -> o.getString("kind")).orElse("");
        return switch (kind) {
            case "web_search" -> {
                JsonFields fields =
                        JsonFields.of(
                                value,
                                "ProviderTool.web_search",
                                Set.of(
                                        "kind",
                                        "max_uses",
                                        "allowed_domains",
                                        "blocked_domains",
                                        "user_location"));
                JsonValue location = fields.object().get("user_location");
                yield new WebSearch(
                        fields.optionalInt("max_uses"),
                        fields.optionalStrings("allowed_domains"),
                        fields.optionalStrings("blocked_domains"),
                        location == null || location.isNull()
                                ? null
                                : UserLocation.fromJson(location));
            }
            case "web_fetch" -> {
                JsonFields fields =
                        JsonFields.of(
                                value,
                                "ProviderTool.web_fetch",
                                Set.of(
                                        "kind",
                                        "max_uses",
                                        "allowed_domains",
                                        "blocked_domains",
                                        "max_content_tokens"));
                yield new WebFetch(
                        fields.optionalInt("max_uses"),
                        fields.optionalStrings("allowed_domains"),
                        fields.optionalStrings("blocked_domains"),
                        fields.optionalInt("max_content_tokens"));
            }
            default ->
                    throw new LlmProviderError.Configuration(
                                    "unknown ProviderTool kind '" + kind + "'")
                            .toException();
        };
    }

    /**
     * The provider searches the web.
     *
     * @param maxUses most searches in one request
     * @param allowedDomains only domains to search
     * @param blockedDomains domains to leave out
     * @param userLocation place to search from
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record WebSearch(
            @Nullable Integer maxUses,
            @Nullable List<String> allowedDomains,
            @Nullable List<String> blockedDomains,
            @Nullable UserLocation userLocation)
            implements ProviderTool {
        /** Compact constructor copying the lists defensively. */
        public WebSearch {
            allowedDomains = allowedDomains == null ? null : List.copyOf(allowedDomains);
            blockedDomains = blockedDomains == null ? null : List.copyOf(blockedDomains);
        }

        /**
         * Returns a copy with {@link #maxUses()} set.
         *
         * @param maxUses most searches in one request
         * @return copy
         */
        public WebSearch withMaxUses(int maxUses) {
            return new WebSearch(maxUses, allowedDomains, blockedDomains, userLocation);
        }

        /**
         * Returns a copy with {@link #allowedDomains()} set.
         *
         * @param allowedDomains only domains to search
         * @return copy
         */
        public WebSearch withAllowedDomains(List<String> allowedDomains) {
            return new WebSearch(maxUses, allowedDomains, blockedDomains, userLocation);
        }

        /**
         * Returns a copy with {@link #blockedDomains()} set.
         *
         * @param blockedDomains domains to leave out
         * @return copy
         */
        public WebSearch withBlockedDomains(List<String> blockedDomains) {
            return new WebSearch(maxUses, allowedDomains, blockedDomains, userLocation);
        }

        /**
         * Returns a copy with {@link #userLocation()} set.
         *
         * @param userLocation place to search from
         * @return copy
         */
        public WebSearch withUserLocation(UserLocation userLocation) {
            return new WebSearch(maxUses, allowedDomains, blockedDomains, userLocation);
        }
    }

    /**
     * The provider reads pages by their address.
     *
     * @param maxUses most fetches in one request
     * @param allowedDomains only domains to read
     * @param blockedDomains domains not to read
     * @param maxContentTokens most tokens of a page the model gets to read
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    record WebFetch(
            @Nullable Integer maxUses,
            @Nullable List<String> allowedDomains,
            @Nullable List<String> blockedDomains,
            @Nullable Integer maxContentTokens)
            implements ProviderTool {
        /** Compact constructor copying the lists defensively. */
        public WebFetch {
            allowedDomains = allowedDomains == null ? null : List.copyOf(allowedDomains);
            blockedDomains = blockedDomains == null ? null : List.copyOf(blockedDomains);
        }

        /**
         * Returns a copy with {@link #maxUses()} set.
         *
         * @param maxUses most fetches in one request
         * @return copy
         */
        public WebFetch withMaxUses(int maxUses) {
            return new WebFetch(maxUses, allowedDomains, blockedDomains, maxContentTokens);
        }

        /**
         * Returns a copy with {@link #allowedDomains()} set.
         *
         * @param allowedDomains only domains to read
         * @return copy
         */
        public WebFetch withAllowedDomains(List<String> allowedDomains) {
            return new WebFetch(maxUses, allowedDomains, blockedDomains, maxContentTokens);
        }

        /**
         * Returns a copy with {@link #blockedDomains()} set.
         *
         * @param blockedDomains domains not to read
         * @return copy
         */
        public WebFetch withBlockedDomains(List<String> blockedDomains) {
            return new WebFetch(maxUses, allowedDomains, blockedDomains, maxContentTokens);
        }

        /**
         * Returns a copy with {@link #maxContentTokens()} set.
         *
         * @param maxContentTokens most tokens of a page the model gets to read
         * @return copy
         */
        public WebFetch withMaxContentTokens(int maxContentTokens) {
            return new WebFetch(maxUses, allowedDomains, blockedDomains, maxContentTokens);
        }
    }
}
