package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

/** Error text must never echo caller-supplied URLs or identifiers, and edge-space header secrets are refused. */
class ErrorTextTest {
    private static final String CANARY = "pw-canary-4711";

    private static void assertNoEcho(Runnable call) {
        RuntimeException ex = assertThrows(RuntimeException.class, call::run);
        assertFalse(String.valueOf(ex).contains(CANARY), () -> "error leaked the input: " + ex);
        assertFalse(String.valueOf(ex.getMessage()).contains(CANARY));
    }

    @Test
    void malformedBaseUrlIsNotEchoed() {
        for (String raw :
                new String[] {
                    "https://user:" + CANARY + "@host:99999",
                    "https://user:" + CANARY + "@",
                    "https://user:" + CANARY + "@exa mple.com"
                }) {
            assertNoEcho(
                    () ->
                            ProviderProfile.of(
                                    ProviderProfileParams.builder(
                                                    "p", ProviderKind.OPENAI_COMPATIBLE)
                                            .baseUrl(raw)
                                            .credentialRef("key")
                                            .build()));
        }
    }

    @Test
    void invalidIdentifiersAreNotEchoed() {
        String bad = "sk-" + CANARY + " ";
        assertNoEcho(
                () ->
                        ProviderProfile.of(
                                ProviderProfileParams.builder("p", ProviderKind.OPENAI)
                                        .credentialRef(bad)
                                        .build()));
        assertNoEcho(
                () -> ProviderProfile.of(ProviderProfileParams.builder(bad, ProviderKind.OPENAI).build()));
        assertNoEcho(() -> new CredentialRef(bad));
    }

    @Test
    void headerSecretsWithAnEdgeSpaceAreRefusedWithoutEcho() {
        assertNoEcho(() -> ProviderCredential.apiKey("sk-" + CANARY + " "));
        assertNoEcho(() -> ProviderCredential.apiKey(" sk-" + CANARY));
        assertNoEcho(() -> ProviderCredential.apiKey(("sk-" + CANARY + " ").toCharArray()));
    }
}
