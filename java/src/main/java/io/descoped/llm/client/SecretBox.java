package io.descoped.llm.client;

import java.util.function.Function;
import org.jspecify.annotations.Nullable;

/**
 * Package-private abstraction over secret byte storage backends so optional {@code
 * io.descoped.safe:safe-buffers} classes are never loaded unless explicitly opted into.
 */
sealed interface SecretBox extends AutoCloseable permits HeapSecretBox, SafeBuffersSecretBox {

    SecretStorage storage();

    boolean isClosed();

    <R extends @Nullable Object> R withBytes(Function<byte[], R> fn);

    @Override
    void close();
}
