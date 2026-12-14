/**
 * Descoped LLM Client — direct, zero-framework Java 25 client library implementing
 * the {@code descoped/llm-client} v0.1 specification.
 */
module io.descoped.llm.client {
    requires transitive java.net.http;
    requires io.descoped.safe;
    requires tools.jackson.databind;

    exports io.descoped.llm.client;
    exports io.descoped.llm.client.json;
    exports io.descoped.llm.client.error;
    exports io.descoped.llm.client.streaming;
    exports io.descoped.llm.client.routing;
    exports io.descoped.llm.client.schema;
    exports io.descoped.llm.client.cassette;
    exports io.descoped.llm.client.egress;
}
