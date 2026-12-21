package io.descoped.llm.client;

/**
 * Answers typed questions about one state with probabilities, with the provider's credential,
 * limiter, retry policy and observer ({@code spec/v0.1.md} §7.6). {@link Provider#decider()} gives
 * it out; closing the provider ends it.
 */
public interface Decider {

    /**
     * Returns what the provider's wire can send, the same for every model.
     *
     * @return the decision capabilities
     */
    DecisionCapabilities capabilities();

    /**
     * Asks every question of {@code request} about its state in one call, with {@link
     * CancellationToken#none()}.
     *
     * @param request the model, the state and the questions
     * @return one answer per question, in the order asked
     * @throws io.descoped.llm.client.error.LlmProviderException on provider, transport, parse, or
     *     cancellation errors
     */
    default DecisionResponse decide(DecisionRequest request) {
        return decide(request, CancellationToken.none());
    }

    /**
     * Asks every question of {@code request} about its state in one call.
     *
     * @param request the model, the state and the questions
     * @param cancel cooperative cancellation token
     * @return one answer per question, in the order asked
     * @throws io.descoped.llm.client.error.LlmProviderException on provider, transport, parse, or
     *     cancellation errors
     */
    DecisionResponse decide(DecisionRequest request, CancellationToken cancel);
}
