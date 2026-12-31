import { execFileSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

/**
 * Builds the loopback `tck-server` once, before any test runs. The first build can download the pinned Rust toolchain
 * and compile every dependency, which must not count against the time limit of a test.
 */
export function setup(): void {
  const manifest = join(dirname(fileURLToPath(import.meta.url)), "../../tck/server/Cargo.toml");
  execFileSync("cargo", ["build", "--quiet", "--locked", "--manifest-path", manifest], { stdio: "inherit" });
}
