package io.descoped.llm.client;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.safe.SafeBuffersException;
import io.descoped.safe.Secret;
import io.descoped.safe.SecretMemory;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Function;
import org.jspecify.annotations.Nullable;

/**
 * Opt-in {@link SecretBox} backed by the optional {@code io.descoped.safe:safe-buffers} module.
 *
 * <p>This is the sole class in {@code io.descoped.llm.client} that references {@code
 * io.descoped.safe.*}, ensuring the JVM never loads or initializes {@code safe-buffers} unless the
 * caller explicitly opts into {@link SecretStorage#SAFE_BUFFERS}.
 */
final class SafeBuffersSecretBox implements SecretBox {
    private static final String NATIVE_ACCESS_MSG =
            "SecretStorage.SAFE_BUFFERS requires JDK native access; launch with"
                    + " --enable-native-access=io.descoped.safe (module path) or"
                    + " --enable-native-access=ALL-UNNAMED (classpath)";
    private static final String ALLOCATION_FAILED_MSG =
            "SecretStorage.SAFE_BUFFERS guarded memory allocation failed";

    private static volatile @Nullable SecretMemory sharedMemory;

    private final Secret secret;
    private final AtomicBoolean closed = new AtomicBoolean(false);

    private SafeBuffersSecretBox(Secret secret) {
        this.secret = Objects.requireNonNull(secret, "secret");
    }

    private static SecretMemory memory() {
        SecretMemory m = sharedMemory;
        if (m == null) {
            synchronized (SafeBuffersSecretBox.class) {
                m = sharedMemory;
                if (m == null) {
                    if (!SecretMemory.class.getModule().isNativeAccessEnabled()) {
                        throw new LlmProviderError.Configuration(NATIVE_ACCESS_MSG).toException();
                    }
                    try {
                        m = SecretMemory.create(Map.of());
                    } catch (IllegalCallerException err) {
                        throw new LlmProviderError.Configuration(NATIVE_ACCESS_MSG).toException();
                    } catch (SafeBuffersException err) {
                        throw new LlmProviderError.Configuration(ALLOCATION_FAILED_MSG)
                                .toException();
                    }
                    sharedMemory = m;
                }
            }
        }
        return m;
    }

    static SecretBox fromBytes(byte[] bytes) {
        try {
            return new SafeBuffersSecretBox(memory().fromBytes(bytes));
        } catch (IllegalCallerException err) {
            throw new LlmProviderError.Configuration(NATIVE_ACCESS_MSG).toException();
        } catch (SafeBuffersException err) {
            throw new LlmProviderError.Configuration(ALLOCATION_FAILED_MSG).toException();
        }
    }

    static SecretBox fromChars(char[] chars) {
        try {
            return new SafeBuffersSecretBox(memory().fromChars(chars));
        } catch (IllegalCallerException err) {
            throw new LlmProviderError.Configuration(NATIVE_ACCESS_MSG).toException();
        } catch (SafeBuffersException err) {
            throw new LlmProviderError.Configuration(ALLOCATION_FAILED_MSG).toException();
        }
    }

    @Override
    public SecretStorage storage() {
        return SecretStorage.SAFE_BUFFERS;
    }

    @Override
    public boolean isClosed() {
        return closed.get();
    }

    @Override
    public <R extends @Nullable Object> R withBytes(Function<byte[], R> fn) {
        Objects.requireNonNull(fn, "fn");
        if (closed.get()) {
            throw new IllegalStateException("Secret has been closed and wiped");
        }
        return secret.withBytes(fn);
    }

    @Override
    public void close() {
        if (closed.compareAndSet(false, true)) {
            secret.close();
        }
    }

    @Override
    public String toString() {
        return "<redacted:secret>";
    }
}
