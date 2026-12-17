package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import java.util.Objects;
import java.util.function.Supplier;

/**
 * Package-private factory allocating {@link SecretBox} instances for the requested {@link
 * SecretStorage} backend.
 *
 * <p>Never touches {@code io.descoped.safe.*} when {@link SecretStorage#HEAP} is selected. When
 * {@link SecretStorage#SAFE_BUFFERS} is opted into without the optional {@code
 * io.descoped.safe:safe-buffers} module, fails closed with {@link LlmProviderError.Configuration}.
 */
final class SecretHolder {
    private static final String SAFE_BUFFERS_MISSING_MSG =
            "SecretStorage.SAFE_BUFFERS is enabled, but optional dependency"
                    + " 'io.descoped.safe:safe-buffers' is not available: put it on the classpath,"
                    + " or on the module path and resolve it with 'requires io.descoped.safe' or"
                    + " '--add-modules io.descoped.safe'";

    private SecretHolder() {}

    static SecretBox allocate(byte[] bytes, SecretStorage storage) {
        return allocateWith(
                storage,
                () -> HeapSecretBox.fromBytes(bytes),
                () -> SafeBuffersSecretBox.fromBytes(bytes));
    }

    static SecretBox allocateChars(char[] chars, SecretStorage storage) {
        return allocateWith(
                storage,
                () -> HeapSecretBox.fromChars(chars),
                () -> SafeBuffersSecretBox.fromChars(chars));
    }

    private static SecretBox allocateWith(
            SecretStorage storage,
            Supplier<SecretBox> heapSupplier,
            Supplier<SecretBox> safeBuffersSupplier) {
        Objects.requireNonNull(storage, "storage");
        return switch (storage) {
            case HEAP -> heapSupplier.get();
            case SAFE_BUFFERS -> {
                try {
                    yield safeBuffersSupplier.get();
                } catch (LinkageError err) {
                    throw new LlmProviderError.Configuration(SAFE_BUFFERS_MISSING_MSG)
                            .toException();
                }
            }
        };
    }
}
