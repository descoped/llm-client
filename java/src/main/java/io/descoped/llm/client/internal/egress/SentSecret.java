package io.descoped.llm.client.internal.egress;

import java.util.function.Function;
import org.jspecify.annotations.Nullable;

/**
 * One secret a call sent, in a copy of the call's own, kept as the credential it came from keeps its
 * bytes: on the heap, or in guarded native memory when that was opted in.
 */
public interface SentSecret extends AutoCloseable {
    /**
     * The text that replaces the secret in an error, its credential's {@code <redacted:kind>}.
     *
     * @return redacted marker
     */
    String redacted();

    /**
     * How many bytes the secret has; each is one printable ASCII character.
     *
     * @return length in bytes
     */
    int length();

    /**
     * Reads the secret in a scope: the array is wiped when {@code fn} returns.
     *
     * @param <R> the result
     * @param fn reads the bytes and does not keep them
     * @return what {@code fn} returns
     */
    <R extends @Nullable Object> R withBytes(Function<byte[], R> fn);

    /** Wipes the copy. */
    @Override
    void close();
}
