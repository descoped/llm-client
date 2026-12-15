package io.descoped.llm.client;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

/** Manages the loopback {@code tck/server} child process for Layer 2 wire conformance tests. */
final class TckServerGuard implements AutoCloseable {
    private final Process process;
    private final String baseUrl;

    private TckServerGuard(Process process, String baseUrl) {
        this.process = process;
        this.baseUrl = baseUrl;
    }

    static Path repoRoot() {
        Path cwd = Path.of("").toAbsolutePath().normalize();
        if (Files.isRegularFile(cwd.resolve("tck/manifest.json"))) {
            return cwd;
        }
        Path parent = cwd.getParent();
        if (parent != null && Files.isRegularFile(parent.resolve("tck/manifest.json"))) {
            return parent;
        }
        throw new IllegalStateException("Unable to locate repo root from " + cwd);
    }

    static TckServerGuard start(Path root) throws IOException, InterruptedException {
        return start(root, root.resolve("tck/wire"));
    }

    static TckServerGuard start(Path root, Path wireDir) throws IOException, InterruptedException {
        Path manifest = root.resolve("tck/server/Cargo.toml");
        Path bin = root.resolve("tck/server/target/debug/llm-client-tck-server");
        Process build =
                new ProcessBuilder(
                                "cargo",
                                "build",
                                "--quiet",
                                "--locked",
                                "--manifest-path",
                                manifest.toString())
                        .inheritIO()
                        .start();
        int code = build.waitFor();
        if (code != 0) {
            throw new IllegalStateException("tck/server cargo build failed with exit code " + code);
        }

        ProcessBuilder pb;
        if (Files.isRegularFile(bin)) {
            pb =
                    new ProcessBuilder(
                            bin.toString(), "--wire-dir", wireDir.toString(), "--port", "0");
        } else {
            pb =
                    new ProcessBuilder(
                            "cargo",
                            "run",
                            "--quiet",
                            "--locked",
                            "--manifest-path",
                            manifest.toString(),
                            "--",
                            "--wire-dir",
                            wireDir.toString(),
                            "--port",
                            "0");
        }
        pb.redirectError(ProcessBuilder.Redirect.INHERIT);
        Process child = pb.start();
        BufferedReader reader =
                new BufferedReader(
                        new InputStreamReader(child.getInputStream(), StandardCharsets.UTF_8));
        String line = reader.readLine();
        if (line == null || !line.trim().startsWith("TCK_SERVER_URL=")) {
            child.destroyForcibly();
            throw new IllegalStateException("Unexpected tck-server startup line: " + line);
        }
        String url = line.trim().substring("TCK_SERVER_URL=".length());
        return new TckServerGuard(child, url);
    }

    String baseUrl() {
        return baseUrl;
    }

    @Override
    public void close() {
        process.destroyForcibly();
        try {
            process.waitFor();
        } catch (InterruptedException ignored) {
            Thread.currentThread().interrupt();
        }
    }
}
