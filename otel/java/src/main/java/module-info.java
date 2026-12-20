/** OpenTelemetry traces and metrics for {@code io.descoped.llm.client}. */
module io.descoped.llm.client.otel {
    requires transitive io.descoped.llm.client;
    requires transitive io.opentelemetry.api;
    requires io.opentelemetry.common;
    requires io.opentelemetry.context;
    requires static org.jspecify;

    exports io.descoped.llm.client.otel;
}
