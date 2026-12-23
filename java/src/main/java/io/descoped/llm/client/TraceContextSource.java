package io.descoped.llm.client;

import org.jspecify.annotations.Nullable;

/**
 * Gives each HTTP attempt its trace context ({@code spec/v0.3.md} §6.7). Set it with {@link
 * ClientOptions.Builder#traceContext}.
 *
 * <p>It is called once for each attempt of every operation, so a retry and each page of {@code
 * listModels} ask again, on the thread that performs the call, where the thread-locals of the
 * caller's active span are visible. It must not block, and one shared by concurrent calls must be
 * thread-safe. A {@code Throwable} it throws, other than a {@link VirtualMachineError}, is
 * contained: the attempt goes out without the headers.
 */
@FunctionalInterface
public interface TraceContextSource {
    /**
     * The trace context of the attempt that is about to be sent.
     *
     * @return the trace context, or {@code null} to send none
     */
    @SuppressWarnings("exports") // @Nullable in the signature; JSpecify is not transitive on purpose
    @Nullable TraceContext traceContext();
}
