package io.descoped.llm.client;

/**
 * The JSON keys that several variants of one closed vocabulary share, so no variant reads another
 * variant's key.
 */
final class SharedKeys {
    /** The source of a media block, an image's or a document's. */
    static final String SOURCE = "source";

    // The limits of every ProviderTool.WebTool, a web search's and a web fetch's.

    /** How many times the tool may run. */
    static final String MAX_USES = "max_uses";

    /** The only domains the tool may reach. */
    static final String ALLOWED_DOMAINS = "allowed_domains";

    /** The domains the tool must not reach. */
    static final String BLOCKED_DOMAINS = "blocked_domains";

    /** The provider whose object a block or a tool carries. */
    static final String PROVIDER = "provider";

    /** What every kind of Question asks. */
    static final String INSTRUCTIONS = "instructions";

    // The fields that several kinds of Answer have.

    /** The provider's confidence in its answer. */
    static final String CONFIDENCE = "confidence";

    /** The probability of each option or level. */
    static final String PROBABILITIES = "probabilities";

    /** The fields of the provider's answer that no other field names. */
    static final String VENDOR = "vendor";

    private SharedKeys() {}
}
