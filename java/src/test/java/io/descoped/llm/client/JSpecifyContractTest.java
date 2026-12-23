package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.descoped.llm.client.cassette.LlmCassette;
import io.descoped.llm.client.egress.RetryContext;
import io.descoped.llm.client.egress.RetryPolicy;
import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.json.JsonValue;
import io.descoped.llm.client.limiter.AttemptOutcome;
import io.descoped.llm.client.limiter.CallInfo;
import io.descoped.llm.client.limiter.Limiter;
import io.descoped.llm.client.observer.AttemptEndEvent;
import io.descoped.llm.client.observer.CallEndEvent;
import io.descoped.llm.client.routing.ModelRouter;
import io.descoped.llm.client.schema.SchemaValidator;
import io.descoped.llm.client.streaming.ChunkStream;
import io.descoped.llm.client.streaming.SseEvent;
import io.descoped.llm.client.streaming.StreamingChunk;
import java.lang.module.ModuleDescriptor;
import java.lang.reflect.Method;
import java.util.List;
import java.util.Set;
import java.util.stream.Collectors;
import org.jspecify.annotations.NullMarked;
import org.jspecify.annotations.Nullable;
import org.junit.jupiter.api.Test;

/**
 * Verifies the JSpecify nullability contract across every exported package of
 * {@code io.descoped.llm.client} so Kotlin callers and static null checkers see exact non-null and
 * nullable types without pulling {@code org.jspecify} at runtime.
 */
final class JSpecifyContractTest {

    @Test
    void everyExportedPackageIsNullMarked() {
        List<Class<?>> anchors =
                List.of(
                        Provider.class,
                        JsonValue.class,
                        LlmProviderError.class,
                        ChunkStream.class,
                        ModelRouter.class,
                        SchemaValidator.class,
                        LlmCassette.class,
                        RetryPolicy.class,
                        Limiter.class,
                        AttemptEndEvent.class);

        Set<String> anchoredPackages =
                anchors.stream().map(Class::getPackageName).collect(Collectors.toSet());
        Set<String> exportedPackages =
                Provider.class.getModule().getDescriptor().exports().stream()
                        .map(ModuleDescriptor.Exports::source)
                        .collect(Collectors.toSet());

        assertEquals(
                exportedPackages,
                anchoredPackages,
                "Anchor list must match all exported packages");

        for (Class<?> anchor : anchors) {
            Package pkg = anchor.getPackage();
            assertNotNull(pkg, "Package missing for " + anchor.getName());
            assertTrue(
                    pkg.isAnnotationPresent(NullMarked.class),
                    "Exported package must carry @NullMarked: " + pkg.getName());
        }
    }

    @Test
    void jspecifyRequirementIsStaticAndNonTransitive() {
        ModuleDescriptor.Requires req =
                Provider.class.getModule().getDescriptor().requires().stream()
                        .filter(r -> r.name().equals("org.jspecify"))
                        .findFirst()
                        .orElseThrow(
                                () -> new AssertionError("module-info must require org.jspecify"));

        assertTrue(
                req.modifiers().contains(ModuleDescriptor.Requires.Modifier.STATIC),
                "org.jspecify must be requires static");
        assertFalse(
                req.modifiers().contains(ModuleDescriptor.Requires.Modifier.TRANSITIVE),
                "org.jspecify must not be requires transitive");
    }

    @Test
    void representativeNullableReturnTypesCarryNullableAnnotation() throws Exception {
        assertNullableReturn(LlmResponse.class.getMethod("upstreamRoute"));
        assertNullableReturn(LlmRequest.class.getMethod("toolChoice"));
        assertNullableReturn(LlmRequest.class.getMethod("reasoning"));
        assertNullableReturn(ClientOptions.class.getMethod("observer"));
        assertNullableReturn(ContentBlock.ToolUse.class.getMethod("signature"));
        assertNullableReturn(ContentBlock.Text.class.getMethod("phase"));
        assertNullableReturn(StreamingChunk.TextDelta.class.getMethod("phase"));
        assertNullableReturn(ModelInfo.class.getMethod("displayName"));
        assertNullableReturn(JsonValue.JsonObject.class.getMethod("get", String.class));
        assertNullableReturn(AttemptEndEvent.class.getMethod("httpStatus"));
        assertNullableReturn(CallEndEvent.class.getMethod("model"));
        assertNullableReturn(SseEvent.class.getMethod("event"));
        assertNullableReturn(StreamingChunk.MessageDelta.class.getMethod("finishReason"));
        assertNullableReturn(LlmProviderError.RateLimited.class.getMethod("retryAfterSeconds"));
        assertNullableReturn(ClientOptions.class.getMethod("limiter"));
        assertNullableReturn(ClientOptions.class.getMethod("clientIdentity"));
        assertNullableReturn(TraceContextSource.class.getMethod("traceContext"));
        assertNullableReturn(TraceContext.class.getMethod("tracestate"));
        assertNullableReturn(AttemptEndEvent.class.getMethod("queuedMs"));
        assertNullableReturn(RetryContext.class.getMethod("retryAfter"));
        assertNullableReturn(CallInfo.class.getMethod("model"));
        assertNullableReturn(AttemptOutcome.class.getMethod("error"));
    }

    @Test
    void representativeNonNullReturnTypesDoNotCarryNullableAnnotation() throws Exception {
        assertNonNullReturn(LlmResponse.class.getMethod("text"));
        assertNonNullReturn(LlmRequest.class.getMethod("tools"));
        assertNonNullReturn(ClientOptions.class.getMethod("connectTimeout"));
        assertNonNullReturn(ClientOptions.class.getMethod("retryPolicy"));
        assertNonNullReturn(TraceContext.class.getMethod("traceparent"));
        assertNonNullReturn(LlmProviderError.RateLimited.class.getMethod("reason"));
        assertNonNullReturn(ProviderProfile.class.getMethod("id"));
    }

    private static void assertNullableReturn(Method method) {
        assertTrue(
                method.getAnnotatedReturnType().isAnnotationPresent(Nullable.class),
                "Expected @Nullable on return type of "
                        + method.getDeclaringClass().getSimpleName()
                        + "."
                        + method.getName());
    }

    private static void assertNonNullReturn(Method method) {
        assertFalse(
                method.getAnnotatedReturnType().isAnnotationPresent(Nullable.class),
                "Did not expect @Nullable on return type of "
                        + method.getDeclaringClass().getSimpleName()
                        + "."
                        + method.getName());
    }
}
