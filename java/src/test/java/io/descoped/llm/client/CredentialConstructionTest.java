package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import io.descoped.llm.client.error.LlmProviderException;
import org.junit.jupiter.api.Test;

final class CredentialConstructionTest {
    @Test
    void hostedKindWithoutCredentialFailsClosed() {
        for (ProviderKind kind :
                new ProviderKind[] {
                    ProviderKind.OPENAI,
                    ProviderKind.GEMINI,
                    ProviderKind.ANTHROPIC,
                    ProviderKind.OPENROUTER
                }) {
            ProviderProfile profile =
                    ProviderProfile.of(ProviderProfileParams.builder("hosted", kind).build());
            LlmProviderException ex =
                    assertThrows(
                            LlmProviderException.class, () -> LlmProviders.create(profile, null));
            assertEquals("configuration", ex.error().kind());
        }
    }

    @Test
    void remoteOpenAiCompatibleWithoutCredentialFailsClosed() {
        ProviderProfile profile =
                ProviderProfile.of(
                        ProviderProfileParams.builder("remote", ProviderKind.OPENAI_COMPATIBLE)
                                .baseUrl("https://example.com")
                                .build());
        LlmProviderException ex =
                assertThrows(LlmProviderException.class, () -> LlmProviders.create(profile, null));
        assertEquals("configuration", ex.error().kind());
    }

    @Test
    void loopbackOpenAiCompatibleWithoutCredentialBuilds() {
        ProviderProfile profile =
                ProviderProfile.of(
                        ProviderProfileParams.builder("local", ProviderKind.OPENAI_COMPATIBLE)
                                .baseUrl("http://127.0.0.1:11434")
                                .build());
        try (LlmProvider provider = LlmProviders.create(profile, null)) {
            assertEquals(ProviderAuthMode.UNSPECIFIED, provider.authMode());
        }
    }

    @Test
    void oneCredentialBuildsTwoProviders() {
        ProviderProfile claude =
                ProviderProfile.of(
                        ProviderProfileParams.builder("or-claude", ProviderKind.OPENROUTER)
                                .serves(java.util.List.of("anthropic/claude-sonnet-4-5"))
                                .build());
        ProviderProfile gpt =
                ProviderProfile.of(
                        ProviderProfileParams.builder("or-gpt", ProviderKind.OPENROUTER)
                                .serves(java.util.List.of("openai/gpt-6.2-sol"))
                                .build());
        try (ProviderCredential cred = ProviderCredential.apiKey("sk-or-shared");
                LlmProvider first = LlmProviders.create(claude, cred);
                LlmProvider second = LlmProviders.create(gpt, cred)) {
            assertEquals(ProviderAuthMode.API_KEY, first.authMode());
            assertEquals(ProviderAuthMode.API_KEY, second.authMode());
        }
    }
}
