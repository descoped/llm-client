package io.descoped.llm.client.internal.adapters;

import static org.junit.jupiter.api.Assertions.assertEquals;

import io.descoped.llm.client.LlmProvider;
import io.descoped.llm.client.LlmProviders;
import io.descoped.llm.client.ProviderCredential;
import io.descoped.llm.client.ProviderKind;
import io.descoped.llm.client.ProviderProfile;
import io.descoped.llm.client.ProviderProfileParams;
import org.junit.jupiter.api.Test;

/**
 * Chat Completions builds its request URIs from the IDNA ASCII form of an internationalized host
 * for every dialect, including Azure, whose URI carries an {@code api-version} query.
 */
class RequestUriIdnTest {

    private static OpenAiChatProvider chat(ProviderProfile profile, ProviderCredential credential) {
        LlmProvider provider = LlmProviders.create(profile, credential);
        return (OpenAiChatProvider) provider;
    }

    @Test
    void azureInternationalizedHostBuildsAsciiRequestUris() {
        ProviderProfile azure =
                ProviderProfile.of(
                        ProviderProfileParams.builder("az-idn", ProviderKind.OPENAI_COMPATIBLE)
                                .baseUrl("https://exämple.com/")
                                .apiVersion("2024-10-21")
                                .deployment("d")
                                .build());
        try (ProviderCredential credential = ProviderCredential.apiKey("sk-test");
                OpenAiChatProvider provider = chat(azure, credential)) {
            assertEquals(
                    "https://xn--exmple-cua.com/openai/deployments/d/chat/completions"
                            + "?api-version=2024-10-21",
                    provider.endpointUri().toString());
            assertEquals(
                    "https://xn--exmple-cua.com/openai/models?api-version=2024-10-21",
                    provider.modelsUri().toString());
        }
    }

    @Test
    void genericInternationalizedHostBuildsAsciiRequestUris() {
        ProviderProfile generic =
                ProviderProfile.of(
                        ProviderProfileParams.builder("gen-idn", ProviderKind.OPENAI_COMPATIBLE)
                                .baseUrl("https://exämple.com:8443/api")
                                .build());
        try (ProviderCredential credential = ProviderCredential.apiKey("sk-test");
                OpenAiChatProvider provider = chat(generic, credential)) {
            assertEquals(
                    "https://xn--exmple-cua.com:8443/api/v1/chat/completions",
                    provider.endpointUri().toString());
            assertEquals(
                    "https://xn--exmple-cua.com:8443/api/v1/models",
                    provider.modelsUri().toString());
        }
    }
}
