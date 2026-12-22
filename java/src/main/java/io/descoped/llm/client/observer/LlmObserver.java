package io.descoped.llm.client.observer;

/**
 * One optional hook that reports what only the client sees: every HTTP attempt and how each call
 * ended ({@code spec/v0.3.md} §6.5). Set it with {@code ClientOptions.Builder.observer}.
 *
 * <p>Both methods are synchronous and must not block. An observer that throws is contained: the
 * client never lets it change a call's result, lose a response, leak a stream or mask a real
 * error. Callbacks run on the thread that performs the call, so an observer shared by concurrent
 * calls must be thread-safe.
 */
public interface LlmObserver {

    /**
     * Called after every HTTP attempt, in order, before the call's {@link #onCallEnd}.
     *
     * @param event the finished attempt
     */
    default void onAttemptEnd(AttemptEndEvent event) {}

    /**
     * Called exactly once per call, after all of its attempt events.
     *
     * @param event the finished call
     */
    default void onCallEnd(CallEndEvent event) {}
}
