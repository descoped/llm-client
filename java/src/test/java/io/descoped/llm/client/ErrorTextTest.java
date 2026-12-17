package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import io.descoped.llm.client.error.ProfileError;
import io.descoped.llm.client.error.ProfileException;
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
        try (LlmProvider provider = LlmProviders.openaiCompatible("http://127.0.0.1:1")) {
            LlmRequest req =
                    LlmRequest.builder("m", List.of(Message.user("hi")), 16).build();
            LlmProviderException ex =
                    assertThrows(
                            LlmProviderException.class,
                            () -> provider.dispatch(req, CancellationToken.none()));
            assertFalse(
                    (ex + " " + ex.getMessage() + " " + ex.error()).contains("/v1/chat/completions"),
                    () -> "error leaked the request URL: " + ex);
        }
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
            ProfileException ex =
                    assertThrows(
                            ProfileException.class,
                            () ->
                                    ProviderProfile.of(
                                            ProviderProfileParams.builder(
                                                            "p", ProviderKind.OPENAI_COMPATIBLE)
                                                    .baseUrl(raw)
                                                    .build()),
                            raw);
            assertInstanceOf(ProfileError.InvalidBaseUrl.class, ex.error(), raw);
            LlmProviderException direct =
                    assertThrows(
                            LlmProviderException.class,
                            () -> LlmProviders.openaiCompatible(raw).close(),
                            raw);
            assertInstanceOf(LlmProviderError.Configuration.class, direct.error(), raw);
        }
    }

    @Test
    void internationalizedBaseUrlHostIsSentInItsAsciiForm() {
        ProviderProfile profile =
                ProviderProfile.of(
                        ProviderProfileParams.builder("p", ProviderKind.OPENAI_COMPATIBLE)
                                .baseUrl("https://ex\u00e4mple.com:8443/api/")
                                .build());
        // The profile keeps the host as written, as the other languages do (spec §2.3).
        assertEquals("https://ex\u00e4mple.com:8443/api", profile.baseUrl().orElseThrow());
        // The request is built from the IDNA ASCII form, which java.net.http accepts.
        String requestBase =
                io.descoped.llm.client.internal.AsciiHosts.requestBase(
                        profile.baseUrl().orElseThrow());
        assertEquals("https://xn--exmple-cua.com:8443/api", requestBase);
        java.net.http.HttpRequest.newBuilder(
                java.net.URI.create(requestBase + "/v1/chat/completions"));
        try (LlmProvider provider =
                LlmProviders.openaiCompatible("https://ex\u00e4mple.com", "sk-test")) {
            assertEquals(ProviderKind.OPENAI_COMPATIBLE, provider.kind());
        }
    }
}
