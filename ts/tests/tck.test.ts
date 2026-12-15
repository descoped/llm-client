import { type ChildProcess, execFileSync, spawn } from "node:child_process";
import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import { inspect } from "node:util";
import { describe, expect, it } from "vitest";
import {
  ALL_PROVIDER_AUTH_MODES,
  ALL_PROVIDER_CAPABILITIES,
  ALL_PROVIDER_KINDS,
  ALL_REASONING_EFFORTS,
  ALL_ROLES,
  ALL_UPSTREAM_TIMEOUT_PHASES,
  assertNever,
  captureSafeHeaders,
  coerceViaToolUse,
  createProvider,
  exponentialBackoff,
  extractCoercedResponse,
  isStrictConformant,
  jcsCanonicalize,
  LlmClientError,
  MAX_SSE_LINE_BYTES,
  ModelRoutingError,
  parseLlmRequest,
  parseLlmResponse,
  parseModelSpec,
  parseProviderCapability,
  parseRetryAfter,
  parseStreamingChunk,
  ProfileValidationError,
  ProviderCredential,
  ProviderProfile,
  RecordingProvider,
  refuseAmbiguousRoutes,
  ReplayProvider,
  requestDigest,
  requestToJson,
  resolveModelRoute,
  SchemaDialectError,
  SseParser,
  SseParserError,
  StreamAggregator,
  StreamAggregatorError,
  ToolCoercionError,
  validateDialect,
  type ClientOptions,
  type ContentBlock,
  type FinishReason,
  type JsonValue,
  type LlmProviderError,
  type LlmResponse,
  type ModelSpec,
  type ProviderCapability,
  type ProviderKind,
  type ResponseFormat,
  type SafetyCategory,
  type ToolChoice,
} from "../src/index.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, "../..");

function loadJson(filePath: string): unknown {
  return JSON.parse(readFileSync(filePath, "utf8")) as unknown;
}

function deepEqual(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) {
    return true;
  }
  if (typeof a !== typeof b || a === null || b === null) {
    return false;
  }
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) {
      return false;
    }
    for (let i = 0; i < a.length; i++) {
      if (!deepEqual(a[i], b[i])) {
        return false;
      }
    }
    return true;
  }
  if (typeof a === "object" && typeof b === "object") {
    const recA = a as Record<string, unknown>;
    const recB = b as Record<string, unknown>;
    const keysA = Object.keys(recA).filter((k) => recA[k] !== undefined);
    const keysB = Object.keys(recB).filter((k) => recB[k] !== undefined);
    if (keysA.length !== keysB.length) {
      return false;
    }
    for (const k of keysA) {
      if (!Object.hasOwn(recB, k) || !deepEqual(recA[k], recB[k])) {
        return false;
      }
    }
    return true;
  }
  return false;
}

class TckServerGuard {
  readonly #child: ChildProcess;
  readonly baseUrl: string;

  private constructor(child: ChildProcess, baseUrl: string) {
    this.#child = child;
    this.baseUrl = baseUrl;
  }

  static async start(repoRoot: string): Promise<TckServerGuard> {
    const manifest = join(repoRoot, "tck/server/Cargo.toml");
    const bin = join(repoRoot, "tck/server/target/debug/llm-client-tck-server");
    execFileSync("cargo", ["build", "--quiet", "--locked", "--manifest-path", manifest], {
      stdio: "inherit",
    });

    const wireDir = join(repoRoot, "tck/wire");
    const child = existsSync(bin)
      ? spawn(bin, ["--wire-dir", wireDir, "--port", "0"], {
          stdio: ["ignore", "pipe", "inherit"],
        })
      : spawn(
          "cargo",
          [
            "run",
            "--quiet",
            "--locked",
            "--manifest-path",
            manifest,
            "--",
            "--wire-dir",
            wireDir,
            "--port",
            "0",
          ],
          { stdio: ["ignore", "pipe", "inherit"] },
        );

    const stdout = child.stdout;
    if (stdout === null) {
      child.kill();
      throw new Error("tck-server stdout unavailable");
    }

    const url = await new Promise<string>((resolveUrl, rejectUrl) => {
      const rl = createInterface({ input: stdout });
      const cleanup = (): void => {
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

    return new TckServerGuard(child, url);
  }

  async stop(): Promise<void> {
    if (this.#child.exitCode === null && !this.#child.killed) {
      this.#child.kill("SIGKILL");
      await new Promise<void>((res) => {
        this.#child.once("exit", () => res());
      });
    }
  }
}

function parseCredentialFixture(val: Record<string, unknown>): ProviderCredential {
  const kind = val["kind"];
  if (kind === "api_key") {
    return ProviderCredential.apiKey(String(val["key"] ?? ""));
  }
  if (kind === "oauth_bearer") {
    return ProviderCredential.oauthBearer(String(val["token"] ?? ""));
  }
  if (kind === "gcp_adc") {
    const token = typeof val["access_token"] === "string" ? val["access_token"] : undefined;
    return ProviderCredential.gcpAdc(
      String(val["project"] ?? ""),
      String(val["location"] ?? ""),
      token,
    );
  }
  throw LlmClientError.configuration(`unknown credential kind: ${String(kind)}`);
}

function runProfileVectors(passed: string[], failed: string[]): void {
  const doc = loadJson(join(REPO_ROOT, "tck/vectors/profile-validation.json")) as {
    cases: Array<{
      id: string;
      input: unknown;
      expected: {
        ok: boolean;
        normalized?: unknown;
        error_kind?: string;
        field?: string;
      };
    }>;
  };
  for (const c of doc.cases) {
    let ok = false;
    try {
      const profile = ProviderProfile.fromJson(c.input);
      if (c.expected.ok) {
        ok = deepEqual(profile.toJSON(), c.expected.normalized);
        if (!ok) {
          console.error(c.id, "normalized mismatch:", profile.toJSON(), c.expected.normalized);
        }
      } else {
        console.error(c.id, "expected error, got ok:", profile.toJSON());
      }
    } catch (err) {
      if (!c.expected.ok && err instanceof ProfileValidationError) {
        const kindOk = err.kind === c.expected.error_kind;
        let fieldOk = true;
        if (c.expected.field !== undefined) {
          fieldOk =
            (err.error.kind === "unknown_field" || err.error.kind === "field_not_honoured") &&
            err.error.field === c.expected.field;
        }
        ok = kindOk && fieldOk;
        if (!ok) {
          console.error(c.id, "error mismatch:", err.error, c.expected);
        }
      } else {
        console.error(c.id, "unexpected error:", err);
      }
    }
    if (ok) {
      passed.push(c.id);
    } else {
      failed.push(c.id);
    }
  }
}

function runCredentialVectors(passed: string[], failed: string[]): void {
  const doc = loadJson(join(REPO_ROOT, "tck/vectors/credential-redaction.json")) as {
    cases: Array<{
      id: string;
      provider_kind?: ProviderKind;
      credential: Record<string, unknown>;
      expected: {
        ok: boolean;
        auth_mode?: string;
        redacted_string?: string;
        must_not_contain?: string;
        error_kind?: string;
      };
    }>;
  };

  for (const c of doc.cases) {
    let ok = false;
    if (c.provider_kind !== undefined) {
      const cred = parseCredentialFixture(c.credential);
      const profile = ProviderProfile.create({
        id: "tck-cred-check",
        kind: c.provider_kind,
        credential_ref: "cred-1",
        ...(c.provider_kind === "openai_compatible" ? { base_url: "https://example.com" } : {}),
      });
      try {
        using _p = createProvider(profile, cred);
        ok = false;
      } catch (err) {
        ok = err instanceof LlmClientError && err.kind === c.expected.error_kind;
      }
      cred.close();
    } else if (c.expected.ok) {
      try {
        const cred = parseCredentialFixture(c.credential);
        const strVal = String(cred);
        const inspectVal = inspect(cred);
        const jsonVal = JSON.stringify(cred);
        const secret = c.expected.must_not_contain!;
        const expectedRedacted = c.expected.redacted_string!;
        ok =
          cred.authMode() === c.expected.auth_mode &&
          strVal === expectedRedacted &&
          inspectVal === expectedRedacted &&
          jsonVal === JSON.stringify(expectedRedacted) &&
          !strVal.includes(secret) &&
          !inspectVal.includes(secret) &&
          !jsonVal.includes(secret);
        cred.close();
      } catch {
        ok = false;
      }
    } else {
      try {
        parseCredentialFixture(c.credential);
        ok = false;
      } catch (err) {
        ok = err instanceof LlmClientError && err.kind === c.expected.error_kind;
      }
    }
    if (ok) {
      passed.push(c.id);
    } else {
      console.error("FAIL", c.id);
      failed.push(c.id);
    }
  }
}

function runRoutingVectors(passed: string[], failed: string[]): void {
  const doc = loadJson(join(REPO_ROOT, "tck/vectors/model-routing.json")) as {
    catalog: unknown[];
    cases: Array<{
      id: string;
      model: string;
      profiles: unknown[];
      expected: {
        ok: boolean;
        profile_id?: string;
        canonical_model?: string;
        error_kind?: string;
        model?: string;
        providers?: string[];
        profiles?: string[];
      };
    }>;
  };
  const catalog: ModelSpec[] = doc.catalog.map(parseModelSpec);
  for (const c of doc.cases) {
    const profiles = c.profiles.map((p) => ProviderProfile.fromJson(p));
    let ok = false;
    try {
      const route = resolveModelRoute(c.model, catalog, profiles);
      if (c.expected.ok) {
        ok =
          route.profile_id === c.expected.profile_id &&
          route.canonical_model === c.expected.canonical_model;
      }
    } catch (err) {
      if (!c.expected.ok && err instanceof ModelRoutingError) {
        const kindOk = err.kind === c.expected.error_kind;
        let detailOk = false;
        switch (err.error.kind) {
          case "not_in_catalog":
            detailOk = err.error.model === c.expected.model;
            break;
          case "no_configured_provider":
            detailOk =
              err.error.model === c.expected.model &&
              deepEqual(err.error.providers, c.expected.providers);
            break;
          case "ambiguous_provider":
            detailOk =
              err.error.model === c.expected.model &&
              deepEqual(err.error.profiles, c.expected.profiles);
            break;
          default:
            assertNever(err.error);
        }
        ok = kindOk && detailOk;
      }
    }
    if (ok) {
      passed.push(c.id);
    } else {
      console.error("FAIL", c.id);
      failed.push(c.id);
    }
  }
}

function runSseVectors(passed: string[], failed: string[]): void {
  const doc = loadJson(join(REPO_ROOT, "tck/vectors/sse-parser.json")) as {
    cases: Array<{
      id: string;
      chunks?: string[];
      oversized_line_bytes?: number;
      expected: {
        ok: boolean;
        events?: Array<{ event: string | null; data: string }>;
        error_kind?: string;
      };
    }>;
  };
  const encoder = new TextEncoder();

  for (const c of doc.cases) {
    const parser = new SseParser();
    let ok = false;
    try {
      const all: Array<{ event: string | null; data: string }> = [];
      if (c.oversized_line_bytes !== undefined) {
        const buf = new Uint8Array(c.oversized_line_bytes + 1);
        buf.set(encoder.encode("data: "), 0);
        buf.fill(0x61, 6, c.oversized_line_bytes);
        buf[c.oversized_line_bytes] = 0x0a;
        for (const ev of parser.pushBytes(buf)) {
          all.push({ event: ev.event ?? null, data: ev.data });
        }
      } else {
        for (const ch of c.chunks ?? []) {
          for (const ev of parser.pushBytes(encoder.encode(ch))) {
            all.push({ event: ev.event ?? null, data: ev.data });
          }
        }
        for (const ev of parser.finish()) {
          all.push({ event: ev.event ?? null, data: ev.data });
        }
      }
      if (c.expected.ok) {
        ok = deepEqual(all, c.expected.events);
      }
    } catch (err) {
      if (!c.expected.ok && err instanceof SseParserError) {
        ok = err.toLlmClientError().kind === c.expected.error_kind;
      }
    }
    if (ok) {
      passed.push(c.id);
    } else {
      console.error("FAIL", c.id);
      failed.push(c.id);
    }
  }
}

function runAggregatorVectors(passed: string[], failed: string[]): void {
  const doc = loadJson(join(REPO_ROOT, "tck/vectors/stream-aggregator.json")) as {
    cases: Array<{
      id: string;
      chunks: unknown[];
      expected: {
        ok: boolean;
        response?: unknown;
        error_kind?: string;
      };
    }>;
  };

  for (const c of doc.cases) {
    const chunks = c.chunks.map(parseStreamingChunk);
    const agg = new StreamAggregator();
    let ok = false;
    try {
      for (const ch of chunks) {
        agg.push(ch);
      }
      const resp = agg.finalize();
      if (c.expected.ok) {
        const expResp = parseLlmResponse(c.expected.response);
        ok = deepEqual(resp, expResp);
        if (!ok) {
          console.error(c.id, "mismatch:\ngot:", resp, "\nexp:", expResp);
        }
      }
    } catch (err) {
      if (!c.expected.ok && err instanceof StreamAggregatorError) {
        ok = err.kind === c.expected.error_kind;
      } else {
        console.error(c.id, "unexpected err:", err);
      }
    }
    if (ok) {
      passed.push(c.id);
    } else {
      failed.push(c.id);
    }
  }
}

function runSchemaVectors(passed: string[], failed: string[]): void {
  const doc = loadJson(join(REPO_ROOT, "tck/vectors/schema-dialect.json")) as {
    cases: Array<{
      id: string;
      operation: string;
      schema: JsonValue;
      tool_name?: string;
      response?: unknown;
      expected: {
        ok?: boolean;
        path?: string;
        strict?: boolean;
        extracted?: unknown;
      };
    }>;
  };

  for (const c of doc.cases) {
    let ok = false;
    if (c.operation === "validate_dialect") {
      try {
        validateDialect(c.schema);
        ok = c.expected.ok === true;
      } catch (err) {
        if (c.expected.ok === false && err instanceof SchemaDialectError) {
          ok = c.expected.path === undefined || err.violation.path === c.expected.path;
        }
      }
    } else if (c.operation === "is_strict_conformant") {
      ok = isStrictConformant(c.schema) === c.expected.strict;
    } else if (c.operation === "coerce_roundtrip") {
      const toolName = c.tool_name!;
      const [def, choice] = coerceViaToolUse(toolName, "coerce", c.schema);
      const resp = parseLlmResponse(c.response);
      const extracted = extractCoercedResponse(resp, toolName);
      ok =
        def.name === toolName &&
        deepEqual(choice, { kind: "tool", name: toolName }) &&
        deepEqual(extracted, c.expected.extracted);
    }
    if (ok) {
      passed.push(c.id);
    } else {
      console.error("FAIL", c.id);
      failed.push(c.id);
    }
  }
}

function runRetryVectors(passed: string[], failed: string[]): void {
  const doc = loadJson(join(REPO_ROOT, "tck/vectors/retry-policy.json")) as {
    cases: Array<{
      id: string;
      operation: string;
      base_ms?: number;
      ceiling_ms?: number;
      max_retries?: number;
      expected_delays_ms?: number[];
      header?: string;
      now_epoch_s?: number;
      max_retry_after_s?: number;
      expected_delay_ms?: number | null;
    }>;
  };

  for (const c of doc.cases) {
    let ok = false;
    if (c.operation === "backoff_schedule") {
      const got: number[] = [];
      for (let i = 0; i < c.max_retries!; i++) {
        got.push(exponentialBackoff(i, c.base_ms!, c.ceiling_ms!));
      }
      ok = deepEqual(got, c.expected_delays_ms);
    } else if (c.operation === "parse_retry_after") {
      const got = parseRetryAfter(
        c.header!,
        c.now_epoch_s! * 1000,
        c.max_retry_after_s! * 1000,
      );
      ok = got === c.expected_delay_ms;
    }
    if (ok) {
      passed.push(c.id);
    } else {
      console.error("FAIL", c.id);
      failed.push(c.id);
    }
  }
}

function runCassetteVectors(passed: string[], failed: string[]): void {
  const doc = loadJson(join(REPO_ROOT, "tck/vectors/cassette-digest.json")) as {
    cases: Array<{
      id: string;
      request: unknown;
      expected_canonical_json: string;
      expected_sha256_hex: string;
    }>;
  };

  for (const c of doc.cases) {
    const req = parseLlmRequest(c.request);
    const canon = jcsCanonicalize(requestToJson(req));
    const sha = requestDigest(req);
    const ok = canon === c.expected_canonical_json && sha === c.expected_sha256_hex;
    if (ok) {
      passed.push(c.id);
    } else {
      console.error(
        `FAIL ${c.id}\ncanon got: ${canon}\ncanon exp: ${c.expected_canonical_json}\nsha got: ${sha}`,
      );
      failed.push(c.id);
    }
  }
}

async function executeWireScenario(
  serverUrl: string,
  sc: Record<string, unknown>,
): Promise<void> {
  const id = String(sc["id"]);
  const beginRes = await fetch(`${serverUrl}/__tck/session`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ scenario_id: id }),
  });
  const begin = (await beginRes.json()) as { session_id?: string; base_url?: string };
  if (!begin.session_id || !begin.base_url) {
    throw new Error(`missing session_id/base_url in ${JSON.stringify(begin)}`);
  }

  let baseUrl = begin.base_url;
  const profV = sc["profile"] as Record<string, unknown>;
  if (typeof profV["base_url_suffix"] === "string") {
    baseUrl += profV["base_url_suffix"];
  }

  const profile = ProviderProfile.create({
    id: String(profV["id"]),
    kind: profV["kind"] as ProviderKind,
    ...(typeof profV["credential_ref"] === "string"
      ? { credential_ref: profV["credential_ref"] }
      : {}),
    base_url: baseUrl,
    ...(typeof profV["api_version"] === "string" ? { api_version: profV["api_version"] } : {}),
    ...(typeof profV["deployment"] === "string" ? { deployment: profV["deployment"] } : {}),
  });

  const credRaw = sc["credential"];
  const credential =
    credRaw !== undefined && credRaw !== null
      ? parseCredentialFixture(credRaw as Record<string, unknown>)
      : null;

  let capabilitiesOverride: Set<ProviderCapability> | undefined;
  if (Array.isArray(profV["capabilities_override"])) {
    capabilitiesOverride = new Set(
      (profV["capabilities_override"] as unknown[]).map(parseProviderCapability),
    );
  }

  let cancelAfterMs: number | undefined;
  const co = sc["client_options"] as Record<string, unknown> | undefined;
  const opts: ClientOptions = {
    ...(capabilitiesOverride !== undefined ? { capabilitiesOverride } : {}),
    ...(typeof co?.["connect_timeout_ms"] === "number"
      ? { connectTimeoutMs: co["connect_timeout_ms"] }
      : {}),
    ...(typeof co?.["unary_deadline_ms"] === "number"
      ? { unaryDeadlineMs: co["unary_deadline_ms"] }
      : {}),
    ...(typeof co?.["awaiting_response_ms"] === "number"
      ? { awaitingResponseMs: co["awaiting_response_ms"] }
      : {}),
    ...(typeof co?.["stream_idle_ms"] === "number" ? { streamIdleMs: co["stream_idle_ms"] } : {}),
    ...(typeof co?.["retry_backoff_base_ms"] === "number"
      ? { retryBackoffBaseMs: co["retry_backoff_base_ms"] }
      : {}),
    ...(typeof co?.["openrouter_referer"] === "string"
      ? { openrouterReferer: co["openrouter_referer"] }
      : {}),
    ...(typeof co?.["openrouter_title"] === "string"
      ? { openrouterTitle: co["openrouter_title"] }
      : {}),
    ...(co?.["openrouter_provider_preferences"] !== undefined
      ? { openrouterProviderPreferences: co["openrouter_provider_preferences"] as JsonValue }
      : {}),
  };
  if (typeof co?.["cancel_after_ms"] === "number") {
    cancelAfterMs = co["cancel_after_ms"];
  }

  const provider = createProvider(profile, credential, opts);
  const request = parseLlmRequest(sc["request"]);

  const ac = new AbortController();
  let cancelTimer: ReturnType<typeof setTimeout> | undefined;
  if (cancelAfterMs !== undefined) {
    if (cancelAfterMs === 0) {
      ac.abort();
    } else {
      cancelTimer = setTimeout(() => ac.abort(), cancelAfterMs);
    }
  }

  const mode = String(sc["mode"]);
  let chunkCount = 0;
  let response: LlmResponse | undefined;
  let caughtErr: LlmClientError | undefined;

  try {
    if (mode === "unary") {
      response = await provider.dispatch(request, ac.signal);
    } else if (mode === "stream") {
      const stream = await provider.dispatchStream(request, ac.signal);
      const agg = new StreamAggregator();
      for await (const chunk of stream) {
        chunkCount += 1;
        try {
          agg.push(chunk);
        } catch (err) {
          if (err instanceof StreamAggregatorError) {
            throw err.toLlmClientError();
          }
          throw err;
        }
      }
      try {
        response = agg.finalize();
      } catch (err) {
        if (err instanceof StreamAggregatorError) {
          throw err.toLlmClientError();
        }
        throw err;
      }
    } else {
      throw new Error(`unknown mode ${mode}`);
    }
  } catch (err) {
    if (err instanceof LlmClientError) {
      caughtErr = err;
    } else {
      throw err;
    }
  } finally {
    if (cancelTimer !== undefined) {
      clearTimeout(cancelTimer);
    }
    provider.close();
    credential?.close();
  }

  const exp = sc["expected"] as Record<string, unknown>;
  const outcome = String(exp["outcome"]);
  if (outcome === "ok") {
    if (caughtErr !== undefined) {
      throw new Error(`expected ok, got error: ${caughtErr.message} (${JSON.stringify(caughtErr.error)})`);
    }
    const expResp = parseLlmResponse(exp["response"]);
    if (!deepEqual(response, expResp)) {
      throw new Error(
        `response mismatch\ngot: ${JSON.stringify(response, null, 2)}\nexp: ${JSON.stringify(expResp, null, 2)}`,
      );
    }
    if (typeof exp["min_chunks"] === "number" && chunkCount < exp["min_chunks"]) {
      throw new Error(`expected at least ${exp["min_chunks"]} stream chunks, got ${chunkCount}`);
    }
  } else if (outcome === "error") {
    if (caughtErr === undefined) {
      throw new Error(`expected error, got ok response: ${JSON.stringify(response)}`);
    }
    const expErr = exp["error"] as Record<string, unknown>;
    const expKind = String(expErr["kind"]);
    if (caughtErr.kind !== expKind) {
      throw new Error(
        `error kind mismatch: expected '${expKind}', got '${JSON.stringify(caughtErr.error)}'`,
      );
    }
    const e: LlmProviderError = caughtErr.error;
    switch (e.kind) {
      case "capability_unsupported":
        if (e.capability !== expErr["capability"]) {
          throw new Error(
            `capability mismatch: got ${e.capability}, exp ${String(expErr["capability"])}`,
          );
        }
        break;
      case "context_exceeded":
        if (typeof expErr["model"] === "string" && e.model !== expErr["model"]) {
          throw new Error(`model mismatch: got ${e.model}, exp ${expErr["model"]}`);
        }
        break;
      case "transient":
        if (typeof expErr["status"] === "number" && e.status !== expErr["status"]) {
          throw new Error(`status mismatch: got ${e.status}, exp ${expErr["status"]}`);
        }
        break;
      case "upstream_timeout":
        if (typeof expErr["phase"] === "string" && e.phase !== expErr["phase"]) {
          throw new Error(`phase mismatch: got ${e.phase}, exp ${expErr["phase"]}`);
        }
        break;
      case "rate_limited":
        if (
          typeof expErr["retry_after_seconds"] === "number" &&
          e.retry_after_seconds !== expErr["retry_after_seconds"]
        ) {
          throw new Error(
            `retry_after_seconds mismatch: got ${String(e.retry_after_seconds)}, exp ${expErr["retry_after_seconds"]}`,
          );
        }
        break;
      case "cancelled":
      case "configuration":
      case "filtered":
      case "status":
      case "parse":
      case "http":
      case "internal":
        break;
      default:
        assertNever(e);
    }
  } else {
    throw new Error(`unknown expected outcome ${outcome}`);
  }

  // Verify server-side outbound wire expectations (headers, query, body, exchange count).
  const verifyRes = await fetch(`${serverUrl}/__tck/session/${begin.session_id}/verify`, {
    method: "POST",
  });
  const verify = (await verifyRes.json()) as { ok?: boolean; errors?: unknown };
  if (verify.ok !== true) {
    throw new Error(`tck/server wire verification failed: ${JSON.stringify(verify)}`);
  }
}

async function runWireSuites(
  serverUrl: string,
  passed: string[],
  failed: string[],
): Promise<void> {
  const wireDir = join(REPO_ROOT, "tck/wire");
  const files = readdirSync(wireDir)
    .filter((f) => f.endsWith(".json"))
    .sort();

  for (const file of files) {
    const doc = loadJson(join(wireDir, file)) as {
      scenarios: Array<Record<string, unknown>>;
    };
    for (const sc of doc.scenarios) {
      const id = String(sc["id"]);
      try {
        await executeWireScenario(serverUrl, sc);
        passed.push(id);
      } catch (err) {
        console.error(`FAIL ${id}:`, err instanceof Error ? err.message : String(err));
        failed.push(id);
      }
    }
  }
}

describe("@descoped/llm-client TCK conformance and hardening", () => {
  it("passes 100% of tck/manifest.json and verify_parity.py", async () => {
    const manifest = loadJson(join(REPO_ROOT, "tck/manifest.json")) as {
      suites: Array<{ cases: string[] }>;
    };
    const expectedTotal = manifest.suites.reduce((sum, s) => sum + s.cases.length, 0);

    const server = await TckServerGuard.start(REPO_ROOT);
    const passed: string[] = [];
    const failed: string[] = [];

    try {
      runProfileVectors(passed, failed);
      runCredentialVectors(passed, failed);
      runRoutingVectors(passed, failed);
      runSseVectors(passed, failed);
      runAggregatorVectors(passed, failed);
      runSchemaVectors(passed, failed);
      runRetryVectors(passed, failed);
      runCassetteVectors(passed, failed);
      await runWireSuites(server.baseUrl, passed, failed);
    } finally {
      await server.stop();
    }

    const reportPath = join(REPO_ROOT, "tck-report-ts.json");
    const report = {
      spec_version: "0.1",
      language: "ts",
      passed,
      failed,
      skipped: [],
    };
    writeFileSync(reportPath, `${JSON.stringify(report, null, 2)}\n`, "utf8");

    expect(failed).toEqual([]);
    expect(passed.length).toBe(expectedTotal);

    const out = execFileSync(
      "python3",
      [
        join(REPO_ROOT, "tck/verify_parity.py"),
        "--manifest",
        join(REPO_ROOT, "tck/manifest.json"),
        "--repo-root",
        REPO_ROOT,
        "--reports",
        reportPath,
      ],
      { encoding: "utf8" },
    );
    expect(out.trim()).toContain(`${expectedTotal} required cases verified`);
    expect(out.trim()).toContain("1 language report(s) at 100% parity");
  });

  it("records and replays cassettes with FIFO miss failing closed", async () => {
    const server = await TckServerGuard.start(REPO_ROOT);
    try {
      const beginRes = await fetch(`${server.baseUrl}/__tck/session`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ scenario_id: "wire/openai-chat/loopback-authless-unary" }),
      });
      const begin = (await beginRes.json()) as { base_url: string };

      const profile = ProviderProfile.create({
        id: "ollama-local",
        kind: "openai_compatible",
        base_url: begin.base_url,
      });
      using inner = createProvider(profile, null);
      using recorder = new RecordingProvider(inner);

      const req = parseLlmRequest({
        model: "qwen3-coder",
        messages: [{ role: "user", content: [{ kind: "text", text: "Hello local" }] }],
        max_tokens: 64,
        tools: [],
        response_format: { kind: "auto" },
        sampling: { temperature: 0.2 },
      });

      const liveResp = await recorder.dispatch(req);
      const cassette = recorder.toCassette("local-echo");
      using replayer = ReplayProvider.fromCassette("openai_compatible", cassette);
      const replayResp = await replayer.dispatch(req);
      expect(replayResp).toEqual(liveResp);

      // Exhausted FIFO queue fails closed with internal error.
      await expect(replayer.dispatch(req)).rejects.toSatisfy(
        (err: unknown) => err instanceof LlmClientError && err.kind === "internal",
      );

      // Pre-cancelled replay fails closed with cancelled.
      const ac = new AbortController();
      ac.abort();
      await expect(replayer.dispatch(req, ac.signal)).rejects.toSatisfy(
        (err: unknown) => err instanceof LlmClientError && err.kind === "cancelled",
      );
    } finally {
      await server.stop();
    }
  });

  it("matches every closed vocabulary exhaustively with assertNever canaries", () => {
    for (const k of ALL_PROVIDER_KINDS) {
      switch (k) {
        case "openai":
        case "openai_compatible":
        case "gemini":
        case "anthropic":
        case "openrouter":
          break;
        default:
          assertNever(k);
      }
    }
    for (const p of ALL_UPSTREAM_TIMEOUT_PHASES) {
      switch (p) {
        case "request_deadline":
        case "awaiting_response":
        case "stream_idle":
          break;
        default:
          assertNever(p);
      }
    }
    for (const a of ALL_PROVIDER_AUTH_MODES) {
      switch (a) {
        case "unspecified":
        case "api_key":
        case "oauth_bearer":
        case "gcp_adc":
          break;
        default:
          assertNever(a);
      }
    }
    for (const e of ALL_REASONING_EFFORTS) {
      switch (e) {
        case "none":
        case "minimal":
        case "low":
        case "medium":
        case "high":
          break;
        default:
          assertNever(e);
      }
    }
    for (const cap of ALL_PROVIDER_CAPABILITIES) {
      switch (cap) {
        case "basic_completion":
        case "streaming":
        case "tool_use":
        case "structured_outputs":
        case "multi_turn_reasoning":
        case "prompt_caching":
          break;
        default:
          assertNever(cap);
      }
    }
    for (const role of ALL_ROLES) {
      switch (role) {
        case "system":
        case "user":
        case "assistant":
          break;
        default:
          assertNever(role);
      }
    }
    const safetyList: SafetyCategory[] = [
      { kind: "safety" },
      { kind: "recitation" },
      { kind: "blocklist" },
      { kind: "prohibited_content" },
      { kind: "sensitive_pii" },
      { kind: "malformed_tool_call" },
      { kind: "cyber" },
      { kind: "bio" },
      { kind: "frontier_llm" },
      { kind: "general_harms" },
      { kind: "other", reason: "x" },
    ];
    for (const s of safetyList) {
      switch (s.kind) {
        case "safety":
        case "recitation":
        case "blocklist":
        case "prohibited_content":
        case "sensitive_pii":
        case "malformed_tool_call":
        case "cyber":
        case "bio":
        case "frontier_llm":
        case "general_harms":
        case "other":
          break;
        default:
          assertNever(s);
      }
    }
    const rfList: ResponseFormat[] = [{ kind: "auto" }, { kind: "json_schema", name: "n", schema: {} }];
    for (const r of rfList) {
      switch (r.kind) {
        case "auto":
        case "json_schema":
          break;
        default:
          assertNever(r);
      }
    }
    const tcList: ToolChoice[] = [
      { kind: "auto" },
      { kind: "none" },
      { kind: "required" },
      { kind: "tool", name: "t" },
    ];
    for (const tc of tcList) {
      switch (tc.kind) {
        case "auto":
        case "none":
        case "required":
        case "tool":
          break;
        default:
          assertNever(tc);
      }
    }
    const frList: FinishReason[] = [
      { kind: "end_turn" },
      { kind: "max_tokens" },
      { kind: "stop_sequence" },
      { kind: "tool_use" },
      { kind: "filtered", reason: { kind: "safety" } },
    ];
    for (const fr of frList) {
      switch (fr.kind) {
        case "end_turn":
        case "max_tokens":
        case "stop_sequence":
        case "tool_use":
        case "filtered":
          break;
        default:
          assertNever(fr);
      }
    }
    const blocks: ContentBlock[] = [
      { kind: "text", text: "a" },
      { kind: "tool_use", id: "1", name: "n", input: {} },
      { kind: "tool_result", tool_use_id: "1", output: "ok", is_error: false },
      { kind: "thinking", text: "t" },
      { kind: "redacted_thinking", data: "d" },
    ];
    for (const c of blocks) {
      switch (c.kind) {
        case "text":
        case "tool_use":
        case "tool_result":
        case "thinking":
        case "redacted_thinking":
          break;
        default:
          assertNever(c);
      }
    }
    expect(true).toBe(true);
  });

  it("enforces fail-closed review regressions", () => {
    // 1. Unknown fields on core request/sampling/tool/model structs fail closed.
    expect(() =>
      parseLlmRequest({
        model: "gpt-6.2-sol",
        messages: [{ role: "user", content: [{ kind: "text", text: "hi" }] }],
        max_tokens: 64,
        sampling: { temprature: 0.2 },
      }),
    ).toThrow(/unknown field 'temprature'/);

    expect(() =>
      parseLlmRequest({
        model: "gpt-6.2-sol",
        messages: [{ role: "user", content: [{ kind: "text", text: "hi", extra: 1 }] }],
        max_tokens: 64,
      }),
    ).toThrow(/unknown field 'extra'/);

    expect(() =>
      parseModelSpec({
        provider: "openai",
        id: "m1",
        context_window: 1000,
        max_output: 100,
        capabilities: ["basic_completion"],
        rogue_key: true,
      }),
    ).toThrow(/unknown field 'rogue_key'/);

    // 2. Hostile Vertex project/location values must be rejected in ProviderCredential.gcpAdc.
    expect(() =>
      ProviderCredential.gcpAdc("my-proj", "attacker.example/x", "tok"),
    ).toThrow(LlmClientError);
    expect(() =>
      ProviderCredential.gcpAdc("../evil", "us-central1", "tok"),
    ).toThrow(LlmClientError);
    const validAdc = ProviderCredential.gcpAdc("my-proj-1", "us-central1", "tok");
    expect(validAdc.authMode()).toBe("gcp_adc");
    expect(String(validAdc)).toBe("<redacted:gcp_adc>");
    validAdc.close();
    expect(validAdc.isClosed).toBe(true);

    // Closed credential fails closed on provider creation.
    const gemProfile = ProviderProfile.create({
      id: "gem-closed",
      kind: "gemini",
      credential_ref: "adc-ref",
    });
    expect(() => createProvider(gemProfile, validAdc)).toThrow(/closed/);

    // 3. Exact 1 MiB SSE line ending with CRLF succeeds; 1 MiB + 1 byte fails.
    const encoder = new TextEncoder();
    const parser1 = new SseParser();
    const exactLine = new Uint8Array(MAX_SSE_LINE_BYTES + 4);
    exactLine.set(encoder.encode("data: "), 0);
    exactLine.fill(0x61, 6, MAX_SSE_LINE_BYTES);
    exactLine.set(encoder.encode("\r\n\r\n"), MAX_SSE_LINE_BYTES);
    const events = parser1.pushBytes(exactLine);
    expect(events.length).toBe(1);
    expect(events[0]!.data.length).toBe(MAX_SSE_LINE_BYTES - 6);

    const parser2 = new SseParser();
    const overLine = new Uint8Array(MAX_SSE_LINE_BYTES + 3);
    overLine.set(encoder.encode("data: "), 0);
    overLine.fill(0x61, 6, MAX_SSE_LINE_BYTES + 1);
    overLine.set(encoder.encode("\r\n"), MAX_SSE_LINE_BYTES + 1);
    expect(() => parser2.pushBytes(overLine)).toThrow(SseParserError);

    // 4. Conflicting canonical_model aliases on the same profile fail closed as ambiguous_provider.
    const dupProfile = ProviderProfile.create({
      id: "dup",
      kind: "openai",
      credential_ref: "ref",
    });
    const dupCatalog: ModelSpec[] = [
      parseModelSpec({
        id: "m-one",
        aliases: ["shared"],
        provider: "openai",
        display_name: "One",
        context_window: 128000,
        max_output: 4096,
        capabilities: ["basic_completion"],
      }),
      parseModelSpec({
        id: "m-two",
        aliases: ["shared"],
        provider: "openai",
        display_name: "Two",
        context_window: 128000,
        max_output: 4096,
        capabilities: ["basic_completion"],
      }),
    ];
    expect(() => resolveModelRoute("shared", dupCatalog, [dupProfile])).toThrow(
      ModelRoutingError,
    );
    try {
      resolveModelRoute("shared", dupCatalog, [dupProfile]);
    } catch (err) {
      expect(err instanceof ModelRoutingError && err.kind === "ambiguous_provider").toBe(true);
    }

    // 5. refuseAmbiguousRoutes succeeds when unambiguous and fails on ambiguous canonical IDs.
    expect(() => refuseAmbiguousRoutes(dupCatalog, [dupProfile])).not.toThrow();
    const dupProfile2 = ProviderProfile.create({
      id: "dup2",
      kind: "openai",
      credential_ref: "ref",
    });
    expect(() => refuseAmbiguousRoutes(dupCatalog, [dupProfile, dupProfile2])).toThrow(
      ModelRoutingError,
    );

    // 6. Safe diagnostic header allowlist excludes secrets and renders non-ASCII safely.
    const safe = captureSafeHeaders({
      Authorization: "Bearer super-secret",
      "X-API-Key": "sk-secret",
      "Retry-After": "12",
      "X-Request-Id": "req-42",
      "X-RateLimit-Remaining": "5",
      "Anthropic-RateLimit-Tokens-Reset": "2026-01-01T00:00:00Z",
      "Request-Id": "bad-\u00e9-val",
    });
    expect(safe).toEqual({
      "anthropic-ratelimit-tokens-reset": "2026-01-01T00:00:00Z",
      "request-id": "<non-ascii>",
      "retry-after": "12",
      "x-ratelimit-remaining": "5",
      "x-request-id": "req-42",
    });

    // 7. CoercionError variants.
    const noToolResp: LlmResponse = {
      content: [{ kind: "text", text: "plain" }],
      finish_reason: { kind: "end_turn" },
      usage: { input_tokens: 1, output_tokens: 1, cached_tokens: 0 },
      model_id: "m",
    };
    expect(() => extractCoercedResponse(noToolResp, "extract")).toThrow(ToolCoercionError);
    try {
      extractCoercedResponse(noToolResp, "extract");
    } catch (err) {
      expect(err instanceof ToolCoercionError && err.kind === "no_tool_use_block").toBe(true);
    }
    const wrongToolResp: LlmResponse = {
      content: [{ kind: "tool_use", id: "1", name: "other", input: {} }],
      finish_reason: { kind: "tool_use" },
      usage: { input_tokens: 1, output_tokens: 1, cached_tokens: 0 },
      model_id: "m",
    };
    try {
      extractCoercedResponse(wrongToolResp, "extract");
    } catch (err) {
      expect(
        err instanceof ToolCoercionError &&
          err.error.kind === "tool_name_mismatch" &&
          err.error.expected === "extract" &&
          err.error.found === "other",
      ).toBe(true);
    }
  });
});
