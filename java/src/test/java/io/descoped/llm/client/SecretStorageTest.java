package io.descoped.llm.client;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.descoped.llm.client.error.LlmProviderError;
import io.descoped.llm.client.error.LlmProviderException;
import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.TimeUnit;
import java.util.stream.Collectors;
import org.junit.jupiter.api.Test;

final class SecretStorageTest {

    @Test
    void defaultStorageSystemPropertyParsingFailsClosedOnInvalidValues() {
        String previous = System.getProperty(SecretStorage.SYSTEM_PROPERTY);
        try {
            System.clearProperty(SecretStorage.SYSTEM_PROPERTY);
            assertEquals(SecretStorage.HEAP, SecretStorage.defaultStorage());

            System.setProperty(SecretStorage.SYSTEM_PROPERTY, "");
            assertEquals(SecretStorage.HEAP, SecretStorage.defaultStorage());

            System.setProperty(SecretStorage.SYSTEM_PROPERTY, "  false ");
            assertEquals(SecretStorage.HEAP, SecretStorage.defaultStorage());

            System.setProperty(SecretStorage.SYSTEM_PROPERTY, "FALSE");
            assertEquals(SecretStorage.HEAP, SecretStorage.defaultStorage());

            System.setProperty(SecretStorage.SYSTEM_PROPERTY, "true");
            assertEquals(SecretStorage.SAFE_BUFFERS, SecretStorage.defaultStorage());

            System.setProperty(SecretStorage.SYSTEM_PROPERTY, " TRUE ");
            assertEquals(SecretStorage.SAFE_BUFFERS, SecretStorage.defaultStorage());

            for (String invalid : List.of("1", "yes", "ture", "safe-buffers")) {
                System.setProperty(SecretStorage.SYSTEM_PROPERTY, invalid);
                LlmProviderException ex =
                        assertThrows(LlmProviderException.class, SecretStorage::defaultStorage);
                assertInstanceOf(LlmProviderError.Configuration.class, ex.error());
            }

            // CRITICAL regression check: char[] factories must wipe caller array even when
            // defaultStorage() throws on an invalid system property or when storage is null.
            System.setProperty(SecretStorage.SYSTEM_PROPERTY, "yes");
            char[] apiKeyChars = "sk-invalid-prop-canary".toCharArray();
            LlmProviderException apiKeyErr =
                    assertThrows(
                            LlmProviderException.class,
                            () -> ProviderCredential.apiKey(apiKeyChars));
            assertInstanceOf(LlmProviderError.Configuration.class, apiKeyErr.error());
            for (char c : apiKeyChars) {
                assertEquals('\0', c, "apiKey(char[]) must wipe array on invalid property");
            }

            char[] oauthChars = "oauth-invalid-prop-canary".toCharArray();
            LlmProviderException oauthErr =
                    assertThrows(
                            LlmProviderException.class,
                            () -> ProviderCredential.oauthBearer(oauthChars));
            assertInstanceOf(LlmProviderError.Configuration.class, oauthErr.error());
            for (char c : oauthChars) {
                assertEquals('\0', c, "oauthBearer(char[]) must wipe array on invalid property");
            }

            char[] nullStorageChars = "sk-null-storage-canary".toCharArray();
            LlmProviderException nullStorageErr =
                    assertThrows(
                            LlmProviderException.class,
                            () -> ProviderCredential.apiKey(nullStorageChars, null));
            assertInstanceOf(LlmProviderError.Configuration.class, nullStorageErr.error());
            for (char c : nullStorageChars) {
                assertEquals('\0', c, "apiKey(char[], null) must wipe array");
            }
        } finally {
            if (previous == null) {
                System.clearProperty(SecretStorage.SYSTEM_PROPERTY);
            } else {
                System.setProperty(SecretStorage.SYSTEM_PROPERTY, previous);
            }
        }
    }

    @Test
    void heapStorageWipesInputsAndSecretsOnClose() {
        char[] keyChars = "sk-heap-secret-canary".toCharArray();
        ProviderCredential.ApiKey cred = ProviderCredential.apiKey(keyChars, SecretStorage.HEAP);
        try {
            assertEquals(SecretStorage.HEAP, cred.secretStorage());
            assertEquals("<redacted:api_key>", cred.toString());
            assertFalse(cred.isClosed());
            for (char c : keyChars) {
                assertEquals('\0', c, "caller char[] must be wiped immediately");
            }
            String roundTripped =
                    cred.withSecretBytes(b -> new String(b, StandardCharsets.UTF_8));
            assertEquals("sk-heap-secret-canary", roundTripped);
            cred.close();
            cred.close(); // idempotent
            assertTrue(cred.isClosed());
            assertThrows(IllegalStateException.class, () -> cred.withSecretBytes(b -> b.length));
        } finally {
            cred.close();
        }

        char[] oauthChars = "oauth-heap-secret-canary".toCharArray();
        try (ProviderCredential.OauthBearer oauth =
                ProviderCredential.oauthBearer(oauthChars, SecretStorage.HEAP)) {
            assertEquals(SecretStorage.HEAP, oauth.secretStorage());
            assertEquals("<redacted:oauth_bearer>", oauth.toString());
            for (char c : oauthChars) {
                assertEquals('\0', c);
            }
        }

        try (ProviderCredential.GcpAdc adcNoToken =
                ProviderCredential.gcpAdc("proj-1", "us-central1", null, SecretStorage.HEAP)) {
            assertEquals(SecretStorage.HEAP, adcNoToken.secretStorage());
            assertFalse(adcNoToken.hasAccessToken());
        }
    }

    @Test
    void safeBuffersModeMatchesCurrentJvmNativeAccessPolicy() {
        boolean safeBuffersProfileActive =
                "true".equalsIgnoreCase(System.getProperty(SecretStorage.SYSTEM_PROPERTY));
        if (safeBuffersProfileActive) {
            char[] keyChars = "sk-safe-buffers-canary".toCharArray();
            try (ProviderCredential.ApiKey cred = ProviderCredential.apiKey(keyChars)) {
                assertEquals(SecretStorage.SAFE_BUFFERS, cred.secretStorage());
                assertEquals("<redacted:api_key>", cred.toString());
                for (char c : keyChars) {
                    assertEquals('\0', c);
                }
                String value = cred.withSecretBytes(b -> new String(b, StandardCharsets.UTF_8));
                assertEquals("sk-safe-buffers-canary", value);
            }
            try (ProviderCredential.OauthBearer oauth =
                    ProviderCredential.oauthBearer("oauth-safe-buffers-canary")) {
                assertEquals(SecretStorage.SAFE_BUFFERS, oauth.secretStorage());
            }
            try (ProviderCredential.GcpAdc adc =
                    ProviderCredential.gcpAdc("proj-1", "us-central1", "ya29.safe-buffers")) {
                assertEquals(SecretStorage.SAFE_BUFFERS, adc.secretStorage());
                assertTrue(adc.hasAccessToken());
            }
        } else {
            // Default surefire runs with --illegal-native-access=deny: opting into SAFE_BUFFERS
            // must fail closed with LlmProviderError.Configuration without leaking the secret.
            LlmProviderException strErr =
                    assertThrows(
                            LlmProviderException.class,
                            () ->
                                    ProviderCredential.apiKey(
                                            "sk-denied-native-canary", SecretStorage.SAFE_BUFFERS));
            assertInstanceOf(LlmProviderError.Configuration.class, strErr.error());
            assertTrue(strErr.getMessage().contains("--enable-native-access"));
            assertFalse(strErr.getMessage().contains("sk-denied-native-canary"));

            char[] charSecret = "sk-denied-char-canary".toCharArray();
            LlmProviderException charErr =
                    assertThrows(
                            LlmProviderException.class,
                            () -> ProviderCredential.apiKey(charSecret, SecretStorage.SAFE_BUFFERS));
            assertInstanceOf(LlmProviderError.Configuration.class, charErr.error());
            assertFalse(charErr.getMessage().contains("sk-denied-char-canary"));
            for (char c : charSecret) {
                assertEquals('\0', c, "caller char[] must still be wiped on opt-in failure");
            }
        }
    }

    @Test
    void runtimeWithoutSafeBuffersJarWorksInHeapModeAndFailsClosedOnOptIn() throws Exception {
        String javaBin =
                ProcessHandle.current()
                        .info()
                        .command()
                        .orElseThrow(() -> new AssertionError("cannot locate java binary"));
        List<String> allEntries = new ArrayList<>();
        for (String prop : List.of("jdk.module.path", "java.class.path")) {
            String raw = System.getProperty(prop);
            if (raw != null && !raw.isBlank()) {
                for (String entry : raw.split(File.pathSeparator)) {
                    if (!entry.isBlank() && !allEntries.contains(entry)) {
                        allEntries.add(entry);
                    }
                }
            }
        }
        String testClasses =
                SecretStorageTest.class.getProtectionDomain().getCodeSource().getLocation().getPath();
        if (!allEntries.contains(testClasses)) {
            allEntries.add(0, testClasses);
        }
        String fullClasspath = String.join(File.pathSeparator, allEntries);
        String strippedClasspath =
                allEntries.stream()
                        .filter(entry -> !entry.contains("safe-buffers"))
                        .collect(Collectors.joining(File.pathSeparator));
        assertFalse(strippedClasspath.isEmpty(), "stripped classpath must not be empty");
        assertTrue(
                allEntries.stream().anyMatch(entry -> entry.contains("safe-buffers")),
                "expected safe-buffers JAR in test build path");

        // 1. Physically absent safe-buffers JAR (classpath): default HEAP mode works with --illegal-native-access=deny.
        runChildProbe(
                javaBin,
                List.of("--illegal-native-access=deny", "-cp", strippedClasspath),
                "absent-heap-ok");

        // 2. Physically absent safe-buffers JAR (JPMS module path): verifies `requires static io.descoped.safe`.
        String modulePathRaw = System.getProperty("jdk.module.path");
        if (modulePathRaw != null && !modulePathRaw.isBlank()) {
            String strippedModulePath =
                    Arrays.stream(modulePathRaw.split(File.pathSeparator))
                            .filter(entry -> !entry.isBlank() && !entry.contains("safe-buffers"))
                            .collect(Collectors.joining(File.pathSeparator));
            runChildProbe(
                    javaBin,
                    List.of(
                            "--illegal-native-access=deny",
                            "--module-path",
                            strippedModulePath,
                            "--patch-module",
                            "io.descoped.llm.client=" + testClasses,
                            "--add-modules",
                            "io.descoped.llm.client",
                            "-m",
                            "io.descoped.llm.client/" + ChildProbe.class.getName()),
                    "absent-heap-ok",
                    true);
        }

        // 3. Physically absent safe-buffers JAR: opt-in fails closed cleanly.
        runChildProbe(
                javaBin,
                List.of(
                        "--illegal-native-access=deny",
                        "-D" + SecretStorage.SYSTEM_PROPERTY + "=true",
                        "-cp",
                        strippedClasspath),
                "absent-optin-fails-closed");

        // 4. Present safe-buffers JAR WITHOUT --enable-native-access (JDK default warn mode):
        // must still fail closed immediately via Module.isNativeAccessEnabled().
        runChildProbe(
                javaBin,
                List.of(
                        "-D" + SecretStorage.SYSTEM_PROPERTY + "=true",
                        "-cp",
                        fullClasspath),
                "present-no-native-access-fails-closed");

        // 5. Present safe-buffers JAR + native access enabled + opt-in property: SAFE_BUFFERS succeeds.
        runChildProbe(
                javaBin,
                List.of(
                        "--enable-native-access=ALL-UNNAMED",
                        "-D" + SecretStorage.SYSTEM_PROPERTY + "=true",
                        "-cp",
                        fullClasspath),
                "present-optin-ok");

        // 6. Present safe-buffers JAR on the JPMS module path, set up as documented: the optional
        // module is resolved (`requires static` alone never resolves it), native access is granted
        // to it, and the opt-in property selects SAFE_BUFFERS.
        if (modulePathRaw != null && !modulePathRaw.isBlank()) {
            runChildProbe(
                    javaBin,
                    List.of(
                            "--add-modules",
                            "io.descoped.safe",
                            "--enable-native-access=io.descoped.safe",
                            "-D" + SecretStorage.SYSTEM_PROPERTY + "=true",
                            "--module-path",
                            modulePathRaw,
                            "--patch-module",
                            "io.descoped.llm.client=" + testClasses,
                            "-m",
                            "io.descoped.llm.client/" + ChildProbe.class.getName()),
                    "present-optin-ok",
                    true);
        }
    }

    private static void runChildProbe(String javaBin, List<String> jvmArgs, String mode)
            throws Exception {
        runChildProbe(javaBin, jvmArgs, mode, false);
    }

    private static void runChildProbe(
            String javaBin, List<String> jvmArgs, String mode, boolean modularMainAlreadySet)
            throws Exception {
        List<String> cmd = new ArrayList<>();
        cmd.add(javaBin);
        cmd.addAll(jvmArgs);
        if (!modularMainAlreadySet) {
            cmd.add(ChildProbe.class.getName());
        }
        cmd.add(mode);

        Path outputFile = Files.createTempFile("llm-client-probe-", ".log");
        try {
            Process proc =
                    new ProcessBuilder(cmd)
                            .redirectErrorStream(true)
                            .redirectOutput(outputFile.toFile())
                            .start();
            boolean finished = proc.waitFor(30, TimeUnit.SECONDS);
            if (!finished) {
                proc.destroyForcibly();
                proc.waitFor(5, TimeUnit.SECONDS);
            }
            String output = Files.readString(outputFile, StandardCharsets.UTF_8);
            assertTrue(finished, "child JVM timed out in mode=" + mode + ":\n" + output);
            assertEquals(0, proc.exitValue(), "child JVM failed in mode=" + mode + ":\n" + output);
        } finally {
            Files.deleteIfExists(outputFile);
        }
    }

    /** Standalone child JVM entry point verifying optional {@code safe-buffers} behavior. */
    public static final class ChildProbe {
        private ChildProbe() {}

        public static void main(String[] args) {
            if (args.length != 1) {
                throw new IllegalArgumentException("expected single mode arg");
            }
            switch (args[0]) {
                case "absent-heap-ok" -> verifyAbsentHeapOk();
                case "absent-optin-fails-closed" -> verifyAbsentOptInFailsClosed();
                case "present-no-native-access-fails-closed" ->
                        verifyPresentNoNativeAccessFailsClosed();
                case "present-optin-ok" -> verifyPresentOptInOk();
                default -> throw new IllegalArgumentException("unknown mode: " + args[0]);
            }
        }

        private static void verifyAbsentHeapOk() {
            try {
                Class.forName("io.descoped.safe.Secret");
                throw new AssertionError("io.descoped.safe.Secret should be absent from classpath");
            } catch (ClassNotFoundException expected) {
                // Expected: optional dependency is not present.
            }
            ProviderProfile profile =
                    ProviderProfile.of(
                            ProviderProfileParams.builder("openai-probe", ProviderKind.OPENAI)
                                    .build());
            try (ProviderCredential.ApiKey cred = ProviderCredential.apiKey("sk-absent-heap-ok");
                    LlmProvider provider = LlmProviders.create(profile, cred)) {
                if (cred.secretStorage() != SecretStorage.HEAP) {
                    throw new AssertionError("expected HEAP storage, got " + cred.secretStorage());
                }
                if (!"<redacted:api_key>".equals(cred.toString())) {
                    throw new AssertionError("unexpected toString: " + cred);
                }
                if (provider.kind() != ProviderKind.OPENAI) {
                    throw new AssertionError("unexpected provider kind: " + provider.kind());
                }
            }
        }

        private static void verifyAbsentOptInFailsClosed() {
            try {
                Class.forName("io.descoped.safe.Secret");
                throw new AssertionError("io.descoped.safe.Secret should be absent from classpath");
            } catch (ClassNotFoundException expected) {
                // Expected.
            }
            // Both defaultStorage() (via -D...=true) and explicit SecretStorage.SAFE_BUFFERS must fail closed.
            assertMissingSafeBuffersFailure(() -> ProviderCredential.apiKey("sk-absent-secret-1"));
            assertMissingSafeBuffersFailure(
                    () ->
                            ProviderCredential.apiKey(
                                    "sk-absent-secret-2", SecretStorage.SAFE_BUFFERS));
        }

        private static void assertMissingSafeBuffersFailure(Runnable action) {
            try {
                action.run();
                throw new AssertionError("expected LlmProviderException when safe-buffers is absent");
            } catch (LlmProviderException ex) {
                if (!(ex.error() instanceof LlmProviderError.Configuration)) {
                    throw new AssertionError("expected Configuration error, got " + ex.error());
                }
                if (!ex.getMessage().contains("io.descoped.safe:safe-buffers")) {
                    throw new AssertionError("unexpected message: " + ex.getMessage());
                }
                if (ex.getMessage().contains("sk-absent-secret")) {
                    throw new AssertionError("secret leaked in error message!");
                }
            }
        }

        private static void verifyPresentNoNativeAccessFailsClosed() {
            try {
                ProviderCredential.apiKey("sk-warn-mode-canary");
                throw new AssertionError(
                        "expected LlmProviderException when native access is not enabled");
            } catch (LlmProviderException ex) {
                if (!(ex.error() instanceof LlmProviderError.Configuration)) {
                    throw new AssertionError("expected Configuration error, got " + ex.error());
                }
                if (!ex.getMessage().contains("--enable-native-access")) {
                    throw new AssertionError("unexpected message: " + ex.getMessage());
                }
                if (ex.getMessage().contains("sk-warn-mode-canary")) {
                    throw new AssertionError("secret leaked in error message!");
                }
            }
        }

        private static void verifyPresentOptInOk() {
            ProviderProfile profile =
                    ProviderProfile.of(
                            ProviderProfileParams.builder("openai-safe-probe", ProviderKind.OPENAI)
                                    .build());
            ProviderCredential.ApiKey cred = ProviderCredential.apiKey("sk-present-safe-ok");
            try (LlmProvider provider = LlmProviders.create(profile, cred)) {
                if (cred.secretStorage() != SecretStorage.SAFE_BUFFERS) {
                    throw new AssertionError(
                            "expected SAFE_BUFFERS storage, got " + cred.secretStorage());
                }
                cred.close();
                if (!cred.isClosed()) {
                    throw new AssertionError("credential should be closed");
                }
                if (provider.kind() != ProviderKind.OPENAI) {
                    throw new AssertionError("unexpected provider kind");
                }
            } finally {
                cred.close();
            }
        }
    }
}
