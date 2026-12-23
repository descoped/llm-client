import { type ChildProcess, execFileSync, spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { onTestFinished } from "vitest";

/**
 * The loopback `tck-server`, built and started for one test and stopped when that test finishes, also when it times
 * out (its own `finally` never runs while it is stuck). Call `start` only inside a test body.
 */
export class TckServerGuard {
  readonly #child: ChildProcess;
  readonly baseUrl: string;

  private constructor(child: ChildProcess, baseUrl: string) {
    this.#child = child;
    this.baseUrl = baseUrl;
  }

  static async start(repoRoot: string, wireDir: string): Promise<TckServerGuard> {
    const manifest = join(repoRoot, "tck/server/Cargo.toml");
    const bin = join(repoRoot, "tck/server/target/debug/llm-client-tck-server");
    execFileSync("cargo", ["build", "--quiet", "--locked", "--manifest-path", manifest], {
      stdio: "inherit",
    });
    if (!existsSync(bin)) {
      throw new Error(`cargo build left no tck-server binary at ${bin}`);
    }

    // stderr is forwarded, never inherited: an inherited stderr is the vitest worker's pipe to the vitest main
    // process, and a server that outlived a terminated worker would keep that pipe open, so the run would never end.
    const child = spawn(bin, ["--wire-dir", wireDir, "--port", "0"], {
      stdio: ["ignore", "pipe", "pipe"],
    });
    onTestFinished(() => stopChild(child));
    const { stdout, stderr } = child;
    if (stdout === null || stderr === null) {
      child.kill("SIGKILL");
      throw new Error("tck-server stdio unavailable");
    }
    stderr.pipe(process.stderr);

    const url = await new Promise<string>((resolveUrl, rejectUrl) => {
      const rl = createInterface({ input: stdout });
      const timer = setTimeout(() => {
        cleanup();
        rejectUrl(new Error("tck-server printed no startup line within 20 seconds"));
      }, 20_000);
      const cleanup = (): void => {
        clearTimeout(timer);
        rl.close();
        child.off("exit", onExit);
        child.off("error", onError);
      };
      const onExit = (code: number | null): void => {
        cleanup();
        rejectUrl(new Error(`tck-server exited early with code ${String(code)}`));
      };
      const onError = (err: Error): void => {
        cleanup();
        rejectUrl(err);
      };
      child.once("exit", onExit);
      child.once("error", onError);
      rl.once("line", (line) => {
        cleanup();
        const trimmed = line.trim();
        if (!trimmed.startsWith("TCK_SERVER_URL=")) {
          rejectUrl(new Error(`unexpected tck-server startup line: ${JSON.stringify(line)}`));
          return;
        }
        resolveUrl(trimmed.slice("TCK_SERVER_URL=".length));
      });
    });
    // Nothing reads stdout after the startup line; drain it so the server never blocks on a full pipe.
    stdout.resume();

    return new TckServerGuard(child, url);
  }

  stop(): Promise<void> {
    return stopChild(this.#child);
  }
}

async function stopChild(child: ChildProcess): Promise<void> {
  if (child.pid === undefined || child.exitCode !== null || child.signalCode !== null) {
    return;
  }
  const exited = new Promise<void>((res) => {
    child.once("exit", () => res());
  });
  child.kill("SIGKILL");
  await exited;
}
