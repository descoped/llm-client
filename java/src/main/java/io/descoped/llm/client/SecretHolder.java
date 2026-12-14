package io.descoped.llm.client;

import io.descoped.safe.Secret;
import io.descoped.safe.SecretMemory;
import java.util.Map;

/** Package-private holder for the shared guarded {@link SecretMemory} arena. */
final class SecretHolder {
    private static final SecretMemory MEMORY = SecretMemory.create(Map.of());

    private SecretHolder() {}

    static Secret allocate(byte[] bytes) {
        return MEMORY.fromBytes(bytes);
    }

    static Secret allocateChars(char[] chars) {
        return MEMORY.fromChars(chars);
    }
}
