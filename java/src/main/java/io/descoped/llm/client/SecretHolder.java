package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import java.util.Objects;

/**
 * Package-private factory allocating {@link SecretBox} instances for the requested {@link
 * SecretStorage} backend.
 *
 * <p>Never touches {@code io.descoped.safe.*} when {@link SecretStorage#HEAP} is selected. When
 * {@link SecretStorage#SAFE_BUFFERS} is opted into without the optional {@code
 * io.descoped.safe:safe-buffers} module or without JDK native access, fails closed with {@link
 * LlmProviderError.Configuration}.
 */
final class SecretHolder {
    private static final String SAFE_BUFFERS_MISSING_MSG =
            "SecretStorage.SAFE_BUFFERS is enabled, but optional dependency"
                    + " 'io.descoped.safe:safe-buffers' is not available on the module path or"
                    + " classpath";
    private static final String SAFE_BUFFERS_NATIVE_ACCESS_MSG =
            "SecretStorage.SAFE_BUFFERS requires JDK native access; launch with"
                    + " --enable-native-access=io.descoped.safe (module path) or"
                    + " --enable-native-access=ALL-UNNAMED (classpath)";

    private SecretHolder() {}

    static SecretBox allocate(byte[] bytes, SecretStorage storage) {
        Objects.requireNonNull(storage, "storage");
        return switch (storage) {
            case HEAP -> HeapSecretBox.fromBytes(bytes);
            case SAFE_BUFFERS -> {
                try {
                    yield SafeBuffersSecretBox.fromBytes(bytes);
                } catch (LinkageError err) {
                    throw new LlmProviderError.Configuration(SAFE_BUFFERS_MISSING_MSG)
                            .toException();
                } catch (IllegalCallerException err) {
                    throw new LlmProviderError.Configuration(SAFE_BUFFERS_NATIVE_ACCESS_MSG)
                            .toException();
                }
            }
        };
    }

    static SecretBox allocateChars(char[] chars, SecretStorage storage) {
        Objects.requireNonNull(storage, "storage");
        return switch (storage) {
            case HEAP -> HeapSecretBox.fromChars(chars);
            case SAFE_BUFFERS -> {
                try {
                    yield SafeBuffersSecretBox.fromChars(chars);
                } catch (LinkageError err) {
                    throw new LlmProviderError.Configuration(SAFE_BUFFERS_MISSING_MSG)
                            .toException();
                } catch (IllegalCallerException err) {
                    throw new LlmProviderError.Configuration(SAFE_BUFFERS_NATIVE_ACCESS_MSG)
                            .toException();
                }
            }
        };
    }
}
