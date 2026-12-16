package io.descoped.llm.client;

import java.nio.ByteBuffer;
import java.nio.CharBuffer;
import java.nio.charset.CharsetEncoder;
import java.nio.charset.CoderResult;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Objects;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import java.util.function.Function;
import org.jspecify.annotations.Nullable;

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
        CharsetEncoder encoder =
                StandardCharsets.UTF_8
                        .newEncoder()
                        .onMalformedInput(CodingErrorAction.REPORT)
                        .onUnmappableCharacter(CodingErrorAction.REPORT);
        int maxBytes = Math.toIntExact((long) Math.ceil(source.length * (double) encoder.maxBytesPerChar()));
        byte[] tmp = new byte[Math.max(maxBytes, 1)];
        try {
            ByteBuffer out = ByteBuffer.wrap(tmp);
            CharBuffer in = CharBuffer.wrap(source);
            CoderResult res = encoder.encode(in, out, true);
            if (!res.isUnderflow()) {
                throw new IllegalArgumentException("secret characters could not be UTF-8 encoded");
            }
            CoderResult flush = encoder.flush(out);
            if (!flush.isUnderflow()) {
                throw new IllegalArgumentException("secret characters could not be UTF-8 flushed");
            }
            return new HeapSecretBox(Arrays.copyOf(tmp, out.position()));
        } finally {
            Arrays.fill(tmp, (byte) 0);
        }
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
    public <R extends @Nullable Object> R withBytes(Function<byte[], R> fn) {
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
