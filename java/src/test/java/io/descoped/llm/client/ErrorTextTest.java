package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.error.ProfileError;
import io.descoped.llm.client.error.ProfileException;
import io.descoped.llm.client.error.RateLimitReason;
import java.util.List;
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
                                            .build()));
        }
    }

    @Test
    void invalidIdentifiersAreNotEchoed() {
        String bad = "sk-" + CANARY + " ";
        assertNoEcho(
                () -> ProviderProfile.of(ProviderProfileParams.builder(bad, ProviderKind.OPENAI).build()));
    }

    @Test
    void headerSecretsWithAnEdgeSpaceAreRefusedWithoutEcho() {
        assertNoEcho(() -> ProviderCredential.apiKey("sk-" + CANARY + " "));
        assertNoEcho(() -> ProviderCredential.apiKey(" sk-" + CANARY));
        assertNoEcho(() -> ProviderCredential.apiKey(("sk-" + CANARY + " ").toCharArray()));
    }

    @Test
    void transportFailureDoesNotEchoTheRequestUrl() {
        // Nothing listens on port 1.
        try (Provider provider = LlmProviders.openaiCompatible("http://127.0.0.1:1")) {
            LlmRequest req =
                    LlmRequest.builder("m", List.of(Message.user("hi")), 16).build();
            CancellationToken none = CancellationToken.none();
            Chat chat = provider.chat().orElseThrow();
            LlmProviderException ex =
                    assertThrows(LlmProviderException.class, () -> chat.dispatch(req, none));
            assertFalse(
                    (ex + " " + ex.getMessage() + " " + ex.error()).contains("/v1/chat/completions"),
                    () -> "error leaked the request URL: " + ex);
        }
    }

    @Test
    void anErrorWithoutAStatusPrintsNoNumber() {
        assertEquals(
                "upstream error: boom",
                new LlmProviderError.Status(null, "boom").toException().getMessage());
        assertEquals(
                "transient upstream error: busy",
                new LlmProviderError.Transient(null, "busy").toException().getMessage());
        assertEquals(
                "unexpected HTTP status 503: boom",
                new LlmProviderError.Status(503, "boom").toException().getMessage());
        assertEquals(
                "transient upstream error (503): busy",
                new LlmProviderError.Transient(503, "busy").toException().getMessage());
    }

    @Test
    void exceptionMessageNamesTheKindAndTheHttpStatus() {
        assertEquals(
                "unexpected HTTP status 302: ",
                new LlmProviderError.Status(302, "").toException().getMessage());
        assertEquals(
                "unexpected HTTP status 404: Not Found",
                new LlmProviderError.Status(404, "Not Found").toException().getMessage());
        assertEquals(
                "configuration error: x",
                new LlmProviderError.Configuration("x").toException().getMessage());
        assertEquals(
                "rate limited (quota): Insufficient credits",
                new LlmProviderError.RateLimited(RateLimitReason.QUOTA, null, "Insufficient credits")
                        .message());
        assertEquals(
                "rate limited (limiter)",
                new LlmProviderError.RateLimited(RateLimitReason.LIMITER, 2L).message());
        // The record accessors still return the field.
        assertEquals("x", new LlmProviderError.Configuration("x").message());
        assertEquals("Not Found", new LlmProviderError.Status(404, "Not Found").message());
    }

    @Test
    void baseUrlHostThatTheHttpClientCannotAddressIsRefused() {
        for (String raw :
                new String[] {
                    "https://my_host.example.com",
                    "https://a..b",
                    "https://-a.com",
                    "https://ex%41mple.com"
                }) {
            ProviderProfileParams params =
                    ProviderProfileParams.builder("p", ProviderKind.OPENAI_COMPATIBLE)
                            .baseUrl(raw)
                            .build();
            ProfileException ex =
                    assertThrows(ProfileException.class, () -> ProviderProfile.of(params), raw);
            assertInstanceOf(ProfileError.InvalidBaseUrl.class, ex.error(), raw);
            // The factory refuses the URL, so there is no provider to close.
            LlmProviderException direct =
                    assertThrows(
                            LlmProviderException.class,
                            () -> LlmProviders.openaiCompatible(raw),
                            raw);
            assertInstanceOf(LlmProviderError.Configuration.class, direct.error(), raw);
        }
    }
}
