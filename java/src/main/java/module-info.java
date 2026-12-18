/**
 * Descoped LLM Client — direct, zero-framework Java 25 client library implementing
 * the {@code descoped/llm-client} v0.1 specification.
 *
 * <p>By default ({@link io.descoped.llm.client.SecretStorage#HEAP}), secret bytes at rest are held
 * in private mutable {@code byte[]} buffers wiped on close, requiring no optional dependencies or
 * JVM launch flags. Callers may opt into off-heap guarded native memory via optional
 * {@code io.descoped.safe:safe-buffers} ({@code -Dio.descoped.llm.client.safeBuffers=true} or
 * {@link io.descoped.llm.client.SecretStorage#SAFE_BUFFERS}), which requires
 * {@code --enable-native-access=io.descoped.safe} (module path) or
 * {@code --enable-native-access=ALL-UNNAMED} (classpath) on JDK 25+. On the module path the
 * application must also resolve the optional module, with {@code requires io.descoped.safe;} in
 * its own {@code module-info.java} or {@code --add-modules io.descoped.safe}: the {@code requires
 * static} below never resolves it.
 */
module io.descoped.llm.client {
    requires java.net.http;
    requires static io.descoped.safe;
    requires static org.jspecify;
    requires tools.jackson.databind;

    exports io.descoped.llm.client;
    exports io.descoped.llm.client.json;
    exports io.descoped.llm.client.error;
    exports io.descoped.llm.client.streaming;
    exports io.descoped.llm.client.routing;
    exports io.descoped.llm.client.schema;
    exports io.descoped.llm.client.cassette;
    exports io.descoped.llm.client.egress;
    exports io.descoped.llm.client.limiter;
    exports io.descoped.llm.client.observer;
}
