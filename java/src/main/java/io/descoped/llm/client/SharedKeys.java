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

    private SharedKeys() {}
}
