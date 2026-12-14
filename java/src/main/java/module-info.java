/**
 * Descoped LLM Client — direct, zero-framework Java 25 client library implementing
 * the {@code descoped/llm-client} v0.1 specification.
 *
 * <p>Secret bytes at rest are stored in guarded off-heap memory via {@code io.descoped.safe}.
 * On JDK 25+, launching the JVM with {@code --enable-native-access=io.descoped.safe} (on the
 * module path) or {@code --enable-native-access=ALL-UNNAMED} (on the classpath) is
 * <strong>required</strong> to grant guarded native memory access.
 */
module io.descoped.llm.client {
    requires java.net.http;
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
