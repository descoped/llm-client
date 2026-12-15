package io.descoped.llm.client;

import java.nio.ByteBuffer;
import java.nio.CharBuffer;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Objects;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import java.util.function.Function;

/**
 * Default {@link SecretBox} storing secret bytes in a private mutable {@code byte[]} on the JVM
 * heap and wiping them with zeros on {@link #close()}.
 */
final class HeapSecretBox implements SecretBox {
    private final byte[] bytes;
    private final ReentrantReadWriteLock lock = new ReentrantReadWriteLock();
    private volatile boolean closed;

    private HeapSecretBox(byte[] ownedBytes) {
        this.bytes = ownedBytes;
    }

    static HeapSecretBox fromBytes(byte[] source) {
        Objects.requireNonNull(source, "source");
        return new HeapSecretBox(Arrays.copyOf(source, source.length));
    }

    static HeapSecretBox fromChars(char[] source) {
        Objects.requireNonNull(source, "source");
        ByteBuffer encoded = StandardCharsets.UTF_8.encode(CharBuffer.wrap(source));
        byte[] owned = new byte[encoded.remaining()];
        encoded.get(owned);
        if (encoded.hasArray()) {
            Arrays.fill(encoded.array(), (byte) 0);
        }
        return new HeapSecretBox(owned);
    }

    @Override
    public SecretStorage storage() {
        return SecretStorage.HEAP;
    }

    @Override
    public boolean isClosed() {
        return closed;
    }

    @Override
    public <R> R withBytes(Function<byte[], R> fn) {
        Objects.requireNonNull(fn, "fn");
        byte[] copy;
        lock.readLock().lock();
        try {
            if (closed) {
                throw new IllegalStateException("Secret has been closed and wiped");
            }
            copy = Arrays.copyOf(bytes, bytes.length);
        } finally {
            lock.readLock().unlock();
        }
        try {
            return fn.apply(copy);
        } finally {
            Arrays.fill(copy, (byte) 0);
        }
    }

    @Override
    public void close() {
        lock.writeLock().lock();
        try {
            if (!closed) {
                closed = true;
                Arrays.fill(bytes, (byte) 0);
            }
        } finally {
            lock.writeLock().unlock();
        }
    }

    @Override
    public String toString() {
        return "<redacted:secret>";
    }
}
