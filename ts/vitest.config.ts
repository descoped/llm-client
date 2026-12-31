import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    environment: "node",
    include: ["tests/**/*.test.ts"],
    globalSetup: ["tests/tck-server-build.ts"],
    testTimeout: 60_000,
    hookTimeout: 60_000,
    // Used only with --coverage (the SonarCloud workflow). The report's paths start at the repository root, as the
    // analysis reads them.
    coverage: {
      provider: "v8",
      include: ["src/**/*.ts"],
      reporter: [["lcov", { projectRoot: ".." }]],
      reportsDirectory: "coverage",
    },
  },
});
