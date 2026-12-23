import { execFileSync } from "node:child_process";
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { fileURLToPath } from "node:url";
import { inspect, isDeepStrictEqual } from "node:util";
import { describe, expect, it } from "vitest";
import {
  ALL_AIMD_KEYS,
  ALL_IMAGE_BACKGROUNDS,
  ALL_IMAGE_FORMATS,
  ALL_SPEECH_FORMATS,
  ALL_PROVIDER_AUTH_MODES,
  ALL_CHAT_CAPABILITIES,
  ALL_QUESTION_TYPES,
  ALL_PROVIDER_KINDS,
  ALL_REASONING_FIELDS,
  ALL_REASONING_EFFORTS,
  ALL_ROLES,
  ALL_UPSTREAM_TIMEOUT_PHASES,
  AimdCore,
  AimdLimiter,
  anthropic,
  assertNever,
  azureOpenai,
  bodyDelayHint,
  captureSafeHeaders,
  checkDecisionRequest,
  ClientIdentity,
  coerceViaToolUse,
  collectStream,
  createProvider,
  createRequest,
  extractCoercedResponse,
  gemini,
  geminiVertex,
  isStrictConformant,
  jcsCanonicalize,
  LlmClientError,
  MAX_MODEL_LIST_PAGES,
  MAX_SSE_LINE_BYTES,
  ModelRoutingError,
  NoRetry,
  openai,
  openaiCompatible,
  openrouter,
  parseContentBlock,
  parseDecision,
  parseDecisionRequest,
  parseEmbeddingRequest,
  parseTranscriptionRequest,
  parseImageRequest,
  parseSpeechRequest,
  parseLlmRequest,
  parseLlmResponse,
  parseMessage,
  parseModelSpec,
  parseChatCapability,
  parseDelayHint,
  parseStreamingChunk,
  type TokenUsage,
  ProfileValidationError,
  ProviderCredential,
  ProviderProfile,
  RateLimitRetry,
  rateLimitReason,
  RecordingProvider,
  reconcileCatalog,
  refuseAmbiguousRoutes,
  ReplayProvider,
  requestDigest,
  requestToJson,
  ResilientRetry,
  resolveModelRoute,
  systemOne,
  responseParseJson,
  responseText,
  responseContainerId,
  responseThinking,
  responseToolUses,
  SchemaDialectError,
  SseParser,
  SseParserError,
  StreamAggregator,
  StreamAggregatorError,
  toAssistantMessage,
  ToolCoercionError,
  toolErrorMessage,
  toolResultBlock,
  toolResultMessage,
  toolResultsMessage,
  userMessage,
  validateDialect,
  decisionRequestToJson,
  decisionResponseToJson,
  embeddingRequestToJson,
  embeddingResponseToJson,
  imageRequestToJson,
  imageResponseToJson,
  modelInfoToJson,
  modelSpecToJson,
  parseDecisionResponse,
  parseEmbeddingResponse,
  parseImageResponse,
  parseModelInfo,
  parseSpeechChunk,
  parseSpeechResponse,
  parseTranscriptionResponse,
  responseToJson,
  speechChunkToJson,
  speechRequestToJson,
  speechResponseToJson,
  streamingChunkToJson,
  transcriptionRequestToJson,
  transcriptionResponseToJson,
  type AimdParams,
  type AttemptOutcome,
  type CallInfo,
  type ChunkStream,
  type AttemptEndEvent,
  type CallEndEvent,
  type ClientOptions,
  type Limiter,
  type LlmObserver,
  type Operation,
  type Permit,
  type RateLimitReason,
  type RetryContext,
  type RetryDecision,
  type RetryParams,
  type RetryPolicy,
  type RetrySource,
  type Step,
  type UpstreamTimeoutPhase,
  type Answer,
  type ContentBlock,
  type DecisionCapabilities,
  type DecisionResponse,
  type DecisionState,
  type StatePart,
  type FinishReason,
  type Question,
  type QuestionType,
  type JsonValue,
  type LlmCassette,
  type Provider,
  type LlmProviderError,
  type EmbeddingResponse,
  type TranscriptionResponse,
  type ImageResponse,
  type SpeechChunk,
  type SpeechResponse,
  type LlmRequest,
  type LlmResponse,
  type ModelInfo,
  type ModelSpec,
  type ChatCapability,
  type ProviderKind,
  type ReasoningField,
  type ResponseFormat,
  type SafetyCategory,
  type StreamingChunk,
  type ToolChoice,
  type TraceContext,
} from "../src/index.js";
import { TckServerGuard } from "./tck-server-guard.js";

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

/**
 * The request with the credentials the scenario names for its MCP servers (`mcp_authorization`),
 * which the JSON form of a request cannot hold. An entry with `closed: true` is closed once set;
 * one with `close_after_ms` is closed that long after the call starts, which is now, by a timer
 * added to `closeTimers` for the caller to clear when the call ends.
 */
function withMcpAuthorization(
  request: LlmRequest,
  auth: unknown,
  closeTimers?: ReturnType<typeof setTimeout>[],
): LlmRequest {
  if (auth === undefined || auth === null) {
    return request;
  }
  const remaining = new Map(
    Object.entries(auth as Record<string, Record<string, unknown>>).map(([name, value]) => {
      const credential = parseCredentialFixture(value);
      if (value["closed"] === true) {
        credential.close();
      }
      const closeAfterMs = value["close_after_ms"];
      if (typeof closeAfterMs === "number") {
        if (closeTimers === undefined) {
          throw new Error("close_after_ms needs closeTimers");
        }
        closeTimers.push(setTimeout(() => credential.close(), closeAfterMs));
      }
      return [name, credential];
    }),
  );
  const providerTools = (request.provider_tools ?? []).map((tool) =>
    tool.kind !== "mcp"
      ? tool
      : {
          ...tool,
          servers: tool.servers.map((server) => {
            const authorization = remaining.get(server.name);
            remaining.delete(server.name);
            return authorization === undefined ? server : { ...server, authorization };
          }),
        },
  );
  for (const name of remaining.keys()) {
    throw new Error(`mcp_authorization names no server '${name}'`);
  }
  return { ...request, provider_tools: providerTools };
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

/** A refused credential's error must not echo the secret in its message, string or inspect text. */
function refusalHidesSecret(err: LlmClientError, secret: string | undefined): boolean {
  if (secret === undefined) {
    return true;
  }
  return [err.message, String(err), inspect(err)].every((text) => !text.includes(secret));
}

function runCredentialVectors(passed: string[], failed: string[]): void {
  const doc = loadJson(join(REPO_ROOT, "tck/vectors/credential-redaction.json")) as {
    cases: Array<{
      id: string;
      provider_kind?: ProviderKind;
      base_url?: string;
      api_version?: string;
      deployment?: string;
      client_options?: { openrouter_referer?: string; openrouter_title?: string };
      credential: Record<string, unknown> | null;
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
      const cred = c.credential === null ? undefined : parseCredentialFixture(c.credential);
      const baseUrl =
        c.base_url ?? (c.provider_kind === "openai_compatible" ? "https://example.com" : undefined);
      const profile = ProviderProfile.create({
        id: "tck-cred-check",
        kind: c.provider_kind,
        ...(baseUrl === undefined ? {} : { base_url: baseUrl }),
        ...(c.api_version === undefined ? {} : { api_version: c.api_version }),
        ...(c.deployment === undefined ? {} : { deployment: c.deployment }),
      });
      try {
        using _p = createProvider(profile, cred, {
          ...(c.client_options?.openrouter_referer !== undefined
            ? { openrouterReferer: c.client_options.openrouter_referer }
            : {}),
          ...(c.client_options?.openrouter_title !== undefined
            ? { openrouterTitle: c.client_options.openrouter_title }
            : {}),
        });
        ok = c.expected.ok;
      } catch (err) {
        ok =
          !c.expected.ok &&
          err instanceof LlmClientError &&
          err.kind === c.expected.error_kind &&
          refusalHidesSecret(err, c.expected.must_not_contain);
      }
      cred?.close();
    } else if (c.expected.ok) {
      try {
        const cred = parseCredentialFixture(c.credential as Record<string, unknown>);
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
        parseCredentialFixture(c.credential as Record<string, unknown>);
        ok = false;
      } catch (err) {
        ok =
          err instanceof LlmClientError &&
          err.kind === c.expected.error_kind &&
          refusalHidesSecret(err, c.expected.must_not_contain);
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

/** Trust anchors and client identity (spec §6.6): what a provider is built from, and what is refused. */
function runClientTlsVectors(passed: string[], failed: string[]): void {
  const doc = loadJson(join(REPO_ROOT, "tck/vectors/client-tls.json")) as { cases: ClientTlsCase[] };
  for (const c of doc.cases) {
    try {
      checkClientTlsCase(c);
      passed.push(c.id);
    } catch (err) {
      console.error(`FAIL ${c.id}:`, err instanceof Error ? err.message : String(err));
      failed.push(c.id);
    }
  }
}

interface ClientTlsCase {
  id: string;
  base_url: string;
  trust_anchors_pem?: string;
  client_identity?: { certificate_chain_pem: string; private_key_pem: string };
  expected: { ok: boolean; redacted_string?: string; must_not_contain?: string; error_kind?: string };
}

function checkClientTlsCase({ expected, ...c }: ClientTlsCase): void {
  const profile = ProviderProfile.create({ id: "gateway", kind: "openai_compatible", base_url: c.base_url });
  using credential = ProviderCredential.apiKey("key");
  let identity: ClientIdentity | undefined;
  try {
    identity =
      c.client_identity &&
      ClientIdentity.fromPem(c.client_identity.certificate_chain_pem, c.client_identity.private_key_pem);
    const options: ClientOptions = {
      ...(c.trust_anchors_pem !== undefined ? { trustAnchorsPem: c.trust_anchors_pem } : {}),
      ...(identity !== undefined ? { clientIdentity: identity } : {}),
    };
    using _provider = createProvider(profile, credential, options);
    if (expected.redacted_string !== undefined) {
      expect([String(identity), inspect(identity), JSON.parse(JSON.stringify(identity))]).toEqual(
        Array(3).fill(expected.redacted_string),
      );
    }
    if (expected.must_not_contain !== undefined) {
      expect(inspect(options) + JSON.stringify(options)).not.toContain(expected.must_not_contain);
    }
  } catch (err) {
    if (expected.ok || !(err instanceof LlmClientError)) {
      throw err;
    }
    expect(err.kind).toBe(expected.error_kind);
    expect(refusalHidesSecret(err, expected.must_not_contain)).toBe(true);
    return;
  } finally {
    identity?.close();
  }
  expect(expected.ok, "nothing was refused").toBe(true);
}

function runReconcileVectors(passed: string[], failed: string[]): void {
  const doc = loadJson(join(REPO_ROOT, "tck/vectors/catalog-reconciliation.json")) as {
    catalog: unknown[];
    cases: Array<{
      id: string;
      kind: ProviderKind;
      listed: string[];
      expected: { uncataloged: string[]; unlisted: string[] };
    }>;
  };
  const catalog: ModelSpec[] = doc.catalog.map(parseModelSpec);
  for (const c of doc.cases) {
    const listed = c.listed.map((id) => ({ id, capabilities: new Set<ChatCapability>() }));
    const got = reconcileCatalog(c.kind, catalog, listed);
    if (
      deepEqual(got.uncataloged, c.expected.uncataloged) &&
      deepEqual(got.unlisted, c.expected.unlisted)
    ) {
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
      operation?: "resolve_model_route" | "refuse_ambiguous_routes";
      model?: string;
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
      const operation = c.operation ?? "resolve_model_route";
      switch (operation) {
        case "resolve_model_route": {
          const route = resolveModelRoute(c.model ?? "", catalog, profiles);
          ok =
            c.expected.ok &&
            route.profile_id === c.expected.profile_id &&
            route.canonical_model === c.expected.canonical_model;
          break;
        }
        case "refuse_ambiguous_routes":
          refuseAmbiguousRoutes(catalog, profiles);
          ok = c.expected.ok && c.expected.profile_id === undefined;
          break;
        default:
          assertNever(operation);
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

/** Push size for a generated SSE case (spec §8.1). */
const SSE_GENERATED_PUSH_BYTES = 65_536;

/**
 * Builds a generated SSE case: `lines` lines of `data: ` padded with `a` to `line_bytes` bytes,
 * each followed by `\n` except the last when `terminated` is false.
 */
function generatedSseInput(generated: {
  line_bytes: number;
  lines: number;
  terminated: boolean;
}): Uint8Array {
  const { line_bytes: lineBytes, lines, terminated } = generated;
  const input = new Uint8Array((lineBytes + 1) * lines - (terminated ? 0 : 1));
  let offset = 0;
  for (let i = 0; i < lines; i++) {
    input.set(new TextEncoder().encode("data: "), offset);
    input.fill(0x61, offset + 6, offset + lineBytes);
    offset += lineBytes;
    if (terminated || i + 1 < lines) {
      input[offset] = 0x0a;
      offset += 1;
    }
  }
  return input;
}

function runSseVectors(passed: string[], failed: string[]): void {
  const doc = loadJson(join(REPO_ROOT, "tck/vectors/sse-parser.json")) as {
    cases: Array<{
      id: string;
      chunks?: string[];
      push_bytes?: number;
      generated?: { line_bytes: number; lines: number; terminated: boolean };
      expected: {
        ok: boolean;
        events?: Array<{ event: string | null; data: string }>;
        event_data_bytes?: number[];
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
      const pushes: Uint8Array[] = [];
      if (c.generated !== undefined) {
        const input = generatedSseInput(c.generated);
        for (let start = 0; start < input.length; start += SSE_GENERATED_PUSH_BYTES) {
          pushes.push(input.subarray(start, start + SSE_GENERATED_PUSH_BYTES));
        }
      } else if (c.push_bytes !== undefined) {
        const input = encoder.encode((c.chunks ?? []).join(""));
        for (let start = 0; start < input.length; start += c.push_bytes) {
          pushes.push(input.subarray(start, start + c.push_bytes));
        }
      } else {
        for (const ch of c.chunks ?? []) {
          pushes.push(encoder.encode(ch));
        }
      }
      for (const bytes of pushes) {
        for (const ev of parser.pushBytes(bytes)) {
          all.push({ event: ev.event ?? null, data: ev.data });
        }
      }
      // A generated case that expects an error must fail in a push, so `finish` is not called.
      if (c.expected.ok || c.generated === undefined) {
        for (const ev of parser.finish()) {
          all.push({ event: ev.event ?? null, data: ev.data });
        }
      }
      if (c.expected.ok) {
        ok =
          c.expected.event_data_bytes !== undefined
            ? deepEqual(
                all.map((ev) => Buffer.byteLength(ev.data, "utf8")),
                c.expected.event_data_bytes,
              )
            : deepEqual(all, c.expected.events);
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
      let outcome: Record<string, unknown>;
      try {
        outcome = { extracted: extractCoercedResponse(resp, toolName) };
      } catch (err) {
        if (!(err instanceof ToolCoercionError)) {
          throw err;
        }
        outcome = { error: err.error };
      }
      ok =
        def.name === toolName &&
        deepEqual(choice, { kind: "tool", name: toolName }) &&
        deepEqual(outcome, c.expected);
    }
    if (ok) {
      passed.push(c.id);
    } else {
      console.error("FAIL", c.id);
      failed.push(c.id);
    }
  }
}

function runSafeHeaderVectors(
  passed: string[],
  failed: string[],
  notApplicable: string[],
): void {
  const doc = loadJson(join(REPO_ROOT, "tck/vectors/safe-headers.json")) as {
    cases: Array<{
      id: string;
      headers: Array<[string, string]>;
      expected: Record<string, string>;
    }>;
  };

  for (const c of doc.cases) {
    const headers = new Headers();
    // `Headers` refuses CR, LF and NUL, so such a value never reaches the function in this language.
    let refused = false;
    for (const [name, value] of c.headers) {
      try {
        headers.append(name, value);
      } catch {
        refused = true;
      }
    }
    if (refused) {
      notApplicable.push(c.id);
      continue;
    }
    if (deepEqual(captureSafeHeaders(headers), c.expected)) {
      passed.push(c.id);
    } else {
      failed.push(c.id);
    }
  }
}

function runRetryVectors(passed: string[], failed: string[]): void {
  const doc = loadJson(join(REPO_ROOT, "tck/vectors/retry-policy.json")) as {
    cases: Array<Record<string, unknown> & { id: string; operation: string }>;
  };

  for (const c of doc.cases) {
    let ok: boolean;
    switch (c.operation) {
      case "parse_delay_hint": {
        const headers = new Headers();
        for (const [name, value] of Object.entries(c["headers"] as Record<string, string>)) {
          headers.append(name, value);
        }
        const hint = parseDelayHint(headers, (c["now_epoch_s"] as number) * 1000);
        const got = hint === undefined ? null : Math.min(hint, c["cap_ms"] as number);
        ok = got === c["expected_ms"];
        break;
      }
      case "body_delay_hint": {
        const hint = bodyDelayHint(
          c["provider_kind"] as ProviderKind,
          new TextEncoder().encode(c["body"] as string),
          ((c["now_epoch_s"] as number | undefined) ?? 0) * 1000,
        );
        ok = (hint ?? null) === c["expected_ms"];
        break;
      }
      case "rate_limit_reason":
        ok =
          rateLimitReason(
            c["provider_kind"] as ProviderKind,
            new TextEncoder().encode(c["body"] as string),
          ) === c["expected"];
        break;
      case "decide": {
        const policy = buildShippedPolicy(c["policy"] as Record<string, unknown>);
        const decision = policy.decide(retryContextFrom(c["context"] as Record<string, unknown>));
        ok = deepEqual(decisionProjection(decision), c["expected"]);
        break;
      }
      case "decide_sequence": {
        // Every step runs in order on one policy instance, so the retry budget carries across them.
        const policy = buildShippedPolicy(c["policy"] as Record<string, unknown>);
        ok = true;
        const steps = c["steps"] as Array<Record<string, unknown>>;
        for (const [n, step] of steps.entries()) {
          const repeat = typeof step["repeat"] === "number" ? step["repeat"] : 1;
          for (let i = 0; i < repeat; i++) {
            const success = step["success"];
            if (success !== undefined) {
              policy.onSuccess?.(callInfoFrom(success as Record<string, unknown>));
              continue;
            }
            const decision = policy.decide(
              retryContextFrom(step["decide"] as Record<string, unknown>),
            );
            if (!deepEqual(decisionProjection(decision), step["expected"])) {
              console.error(`${c.id}: step ${n} decided otherwise`);
              ok = false;
            }
          }
        }
        break;
      }
      case "construct_policy": {
        let got: string;
        try {
          buildShippedPolicy(c["policy"] as Record<string, unknown>);
          got = "ok";
        } catch (err) {
          got = err instanceof LlmClientError && err.kind === "configuration" ? "configuration" : "other";
        }
        ok = got === c["expected"];
        break;
      }
      default:
        throw new Error(`unknown retry op ${c.operation}`);
    }
    if (ok) {
      passed.push(c.id);
    } else {
      console.error("FAIL", c.id);
      failed.push(c.id);
    }
  }
}

/**
 * A shipped policy from its TCK form: `kind`, durations in `_ms`, `random` fixing `r`, and the budget
 * parameters of `resilient`, passed as given so that construction refuses an invalid one.
 */
function buildShippedPolicy(params: Record<string, unknown>): RetryPolicy {
  const random = params["random"];
  const shared: RetryParams = {
    ...(typeof params["max_retries"] === "number" ? { maxRetries: params["max_retries"] } : {}),
    ...(typeof params["backoff_base_ms"] === "number"
      ? { backoffBaseMs: params["backoff_base_ms"] }
      : {}),
    ...(typeof params["backoff_ceiling_ms"] === "number"
      ? { backoffCeilingMs: params["backoff_ceiling_ms"] }
      : {}),
    ...(typeof params["max_retry_after_ms"] === "number"
      ? { maxRetryAfterMs: params["max_retry_after_ms"] }
      : {}),
    ...(typeof random === "number" ? { random: () => random } : {}),
  };
  switch (params["kind"]) {
    case "rate_limit":
      return new RateLimitRetry(shared);
    case "resilient":
      return new ResilientRetry({
        ...shared,
        ...(typeof params["max_elapsed_ms"] === "number"
          ? { maxElapsedMs: params["max_elapsed_ms"] }
          : {}),
        ...(params["budget_capacity"] !== undefined
          ? { budgetCapacity: params["budget_capacity"] as number }
          : {}),
        ...(params["budget_retry_cost"] !== undefined
          ? { budgetRetryCost: params["budget_retry_cost"] as number }
          : {}),
        ...(params["budget_success_credit"] !== undefined
          ? { budgetSuccessCredit: params["budget_success_credit"] as number }
          : {}),
      });
    case "none":
      return new NoRetry();
    default:
      throw new Error(`unknown policy kind ${String(params["kind"])}`);
  }
}

/** An `LlmProviderError` from its TCK form `{kind, reason?, retry_after_seconds?, status?, phase?}`. */
function errorFrom(v: Record<string, unknown>): LlmProviderError {
  const status = typeof v["status"] === "number" ? { status: v["status"] } : {};
  switch (v["kind"]) {
    case "rate_limited":
      return {
        kind: "rate_limited",
        reason: v["reason"] as RateLimitReason,
        ...(typeof v["retry_after_seconds"] === "number"
          ? { retry_after_seconds: v["retry_after_seconds"] }
          : {}),
      };
    case "transient":
      return { kind: "transient", ...status, detail: "" };
    case "status":
      return { kind: "status", ...status, message: "" };
    case "upstream_timeout":
      return { kind: "upstream_timeout", phase: v["phase"] as UpstreamTimeoutPhase };
    case "http":
      return { kind: "http", detail: "" };
    case "cancelled":
      return { kind: "cancelled" };
    default:
      throw new Error(`unsupported TCK error kind ${String(v["kind"])}`);
  }
}

/** The TCK projection of an error: its kind and the fields a case may state. */
function errorProjection(e: LlmProviderError): Record<string, unknown> {
  switch (e.kind) {
    case "rate_limited":
      return {
        kind: e.kind,
        reason: e.reason,
        ...(e.retry_after_seconds !== undefined ? { retry_after_seconds: e.retry_after_seconds } : {}),
      };
    case "transient":
    case "status":
      return { kind: e.kind, ...(e.status !== undefined ? { status: e.status } : {}) };
    case "upstream_timeout":
      return { kind: e.kind, phase: e.phase };
    case "cancelled":
    case "configuration":
    case "capability_unsupported":
    case "context_exceeded":
    case "filtered":
    case "parse":
    case "http":
    case "internal":
      return { kind: e.kind };
    default:
      return assertNever(e);
  }
}

function callInfoFrom(v: Record<string, unknown>): CallInfo {
  return {
    operation: v["operation"] as Operation,
    provider: v["provider"] as string,
    provider_kind: v["provider_kind"] as ProviderKind,
    ...(typeof v["model"] === "string" ? { model: v["model"] } : {}),
  };
}

function retryContextFrom(v: Record<string, unknown>): RetryContext {
  return {
    ...callInfoFrom(v),
    attempt: v["attempt"] as number,
    elapsed_ms: v["elapsed_ms"] as number,
    error: errorFrom(v["error"] as Record<string, unknown>),
    ...(typeof v["retry_after_ms"] === "number" ? { retry_after_ms: v["retry_after_ms"] } : {}),
  };
}

/** A decision in the TCK's form: `"stop"` or `{ delay_ms, source }`. */
function decisionProjection(decision: RetryDecision): unknown {
  switch (decision.kind) {
    case "stop":
      return "stop";
    case "retry":
      return { delay_ms: decision.delay_ms, source: decision.source };
    default:
      return assertNever(decision);
  }
}

/**
 * A decision from the TCK's scripted form: `"stop"`, `"invalid"` (a retry with a 1.5 ms delay, which is
 * not a whole number of milliseconds) or `{ retry: { delay_ms, source } }`.
 */
function decisionFrom(v: unknown): RetryDecision {
  if (v === "stop") {
    return { kind: "stop" };
  }
  if (v === "invalid") {
    return { kind: "retry", delay_ms: 1.5, source: "backoff" };
  }
  const retry = (v as { retry: { delay_ms: number; source: RetrySource } }).retry;
  return { kind: "retry", delay_ms: retry.delay_ms, source: retry.source };
}

function aimdParamsFrom(v: Record<string, unknown>): AimdParams {
  const num = (name: string): number | undefined =>
    typeof v[name] === "number" ? (v[name] as number) : undefined;
  const params: Record<string, unknown> = {
    key: v["key"],
    initialLimit: num("initial_limit"),
    minLimit: num("min_limit"),
    maxLimit: num("max_limit"),
    decreaseFactor: num("decrease_factor"),
    hintedDecreaseFactor: num("hinted_decrease_factor"),
    maxPauseMs: num("max_pause_ms"),
    maxQueueWaitMs: num("max_queue_wait_ms"),
  };
  return Object.fromEntries(
    Object.entries(params).filter(([, value]) => value !== undefined),
  ) as AimdParams;
}

function outcomeFrom(v: Record<string, unknown>): AttemptOutcome {
  return {
    ...(typeof v["http_status"] === "number" ? { http_status: v["http_status"] } : {}),
    ...(v["error"] !== undefined ? { error: errorFrom(v["error"] as Record<string, unknown>) } : {}),
    ...(typeof v["retry_after_ms"] === "number" ? { retry_after_ms: v["retry_after_ms"] } : {}),
    safe_headers: {},
    ...(v["usage"] === true
      ? { usage: { input_tokens: 0 } }
      : {}),
  };
}

function runLimiterVectors(passed: string[], failed: string[]): void {
  const doc = loadJson(join(REPO_ROOT, "tck/vectors/limiter-aimd.json")) as {
    cases: Array<Record<string, unknown> & { id: string; operation: string }>;
  };
  for (const c of doc.cases) {
    let problem: string | undefined;
    switch (c.operation) {
      case "construct_aimd": {
        let got: string;
        try {
          new AimdCore(aimdParamsFrom(c["limiter"] as Record<string, unknown>));
          got = "ok";
        } catch (err) {
          got = err instanceof LlmClientError && err.kind === "configuration" ? "configuration" : "other";
        }
        if (got !== c["expected"]) {
          problem = `construct: got ${got}`;
        }
        break;
      }
      case "aimd_sequence":
        problem = runAimdSequence(c);
        break;
      default:
        throw new Error(`unknown limiter op ${c.operation}`);
    }
    if (problem === undefined) {
      passed.push(c.id);
    } else {
      console.error(`FAIL ${c.id}: ${problem}`);
      failed.push(c.id);
    }
  }
}

function runAimdSequence(c: Record<string, unknown>): string | undefined {
  const core = new AimdCore(aimdParamsFrom(c["limiter"] as Record<string, unknown>));
  const ids = new Map<string, number>();
  const names = new Map<number, string>();
  const idOf = (name: string): number => {
    let id = ids.get(name);
    if (id === undefined) {
      id = ids.size + 1;
      ids.set(name, id);
      names.set(id, name);
    }
    return id;
  };
  const steps = c["steps"] as Array<Record<string, unknown>>;
  for (const [i, step] of steps.entries()) {
    const now = step["at_ms"] as number;
    let gotStep: Step | undefined;
    if (typeof step["acquire"] === "string") {
      const admission = core.tryAcquire(
        callInfoFrom(step["call"] as Record<string, unknown>),
        idOf(step["acquire"]),
        now,
      );
      let got: unknown;
      switch (admission.kind) {
        case "admitted":
        case "queued":
          got = admission.kind;
          break;
        case "refused":
          got = { refused: { retry_after_seconds: admission.retry_after_seconds ?? null } };
          break;
        default:
          assertNever(admission);
      }
      if (!deepEqual(got, step["expect"])) {
        return `step ${i}: got ${JSON.stringify(got)}, exp ${JSON.stringify(step["expect"])}`;
      }
    }
    if (typeof step["release"] === "string") {
      gotStep = core.release(
        idOf(step["release"]),
        outcomeFrom(step["outcome"] as Record<string, unknown>),
        now,
      );
    }
    if (typeof step["withdraw"] === "string") {
      gotStep = core.withdraw(idOf(step["withdraw"]), now);
    }
    if (step["advance"] === true) {
      gotStep = core.advance(now);
    }
    if (step["expect_step"] !== undefined) {
      if (gotStep === undefined) {
        return `step ${i}: no step to compare`;
      }
      const got = {
        admitted: gotStep.admitted.map((id) => names.get(id)),
        refused: gotStep.refused.map((r) => ({
          id: names.get(r.id),
          retry_after_seconds: r.retry_after_seconds ?? null,
        })),
      };
      if (!deepEqual(got, step["expect_step"])) {
        return `step ${i}: got ${JSON.stringify(got)}, exp ${JSON.stringify(step["expect_step"])}`;
      }
    }
    if (step["expect_snapshot"] !== undefined) {
      const snap = core.snapshot(callInfoFrom(step["snapshot"] as Record<string, unknown>));
      const exp = step["expect_snapshot"] as Record<string, unknown>;
      const ok =
        Math.abs(snap.limit - (exp["limit"] as number)) < 1e-9 &&
        snap.in_flight === exp["in_flight"] &&
        snap.waiting === exp["waiting"] &&
        (snap.paused_until_ms ?? null) === exp["paused_until_ms"];
      if (!ok) {
        return `step ${i}: snapshot ${JSON.stringify(snap)}, exp ${JSON.stringify(exp)}`;
      }
    }
  }
  return undefined;
}

function runCassetteVectors(passed: string[], failed: string[]): void {
  const doc = loadJson(join(REPO_ROOT, "tck/vectors/cassette-digest.json")) as {
    cases: Array<{
      id: string;
      request: unknown;
      mcp_authorization?: unknown;
      expected_canonical_json: string;
      expected_sha256_hex: string;
      must_not_contain?: string[];
    }>;
  };

  for (const c of doc.cases) {
    if ("cassette" in c) {
      continue;
    }
    const req = withMcpAuthorization(parseLlmRequest(c.request), c.mcp_authorization);
    const canon = jcsCanonicalize(requestToJson(req));
    const sha = requestDigest(req);
    let ok = canon === c.expected_canonical_json && sha === c.expected_sha256_hex;
    // An MCP server's token is never in the JSON form, so neither in the digest, and formatting
    // the request shows it redacted (spec §1.6).
    if (c.must_not_contain !== undefined) {
      const shown = inspect(req, { depth: null });
      const forms: Array<[string, string]> = [
        // The object itself, not requestToJson: a toJSON that let the token through shows here.
        ["JSON", JSON.stringify(req)],
        ["canonical JSON", canon],
        ["util.inspect", shown],
      ];
      // A failure names the form and the secret's place in must_not_contain, never its text.
      for (const [i, secret] of c.must_not_contain.entries()) {
        for (const [form, text] of forms) {
          if (text.includes(secret)) {
            console.error(`FAIL ${c.id}: the ${form} form holds must_not_contain[${i}]`);
            ok = false;
          }
        }
      }
      if (!shown.includes("<redacted:oauth_bearer>")) {
        console.error(`FAIL ${c.id}: util.inspect shows no <redacted:oauth_bearer>`);
        ok = false;
      }
    }
    for (const tool of req.provider_tools ?? []) {
      if (tool.kind === "mcp") {
        tool.servers.forEach((server) => server.authorization?.close());
      }
    }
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

function runRequestDecodingVectors(passed: string[], failed: string[]): void {
  const doc = loadJson(join(REPO_ROOT, "tck/vectors/request-decoding.json")) as {
    cases: Array<{
      id: string;
      type?:
        | "embedding_request"
        | "transcription_request"
        | "image_request"
        | "speech_request"
        | "decision_request";
      request: unknown;
      expected: { ok: boolean };
    }>;
  };
  for (const c of doc.cases) {
    let decoded: boolean;
    try {
      switch (c.type) {
        case undefined:
          parseLlmRequest(c.request);
          break;
        case "embedding_request":
          parseEmbeddingRequest(c.request);
          break;
        case "transcription_request":
          parseTranscriptionRequest(c.request);
          break;
        case "image_request":
          parseImageRequest(c.request);
          break;
        case "speech_request":
          parseSpeechRequest(c.request);
          break;
        case "decision_request":
          parseDecisionRequest(c.request);
          break;
        default:
          assertNever(c.type);
      }
      decoded = true;
    } catch (err) {
      if (!(err instanceof LlmClientError) || err.kind !== "configuration") {
        throw err;
      }
      decoded = false;
    }
    if (decoded === c.expected.ok) {
      passed.push(c.id);
    } else {
      console.error(`FAIL ${c.id}: decoded=${decoded}`);
      failed.push(c.id);
    }
  }
}

type JsonFormType =
  | "llm_request"
  | "embedding_request"
  | "transcription_request"
  | "image_request"
  | "speech_request"
  | "decision_request"
  | "llm_response"
  | "embedding_response"
  | "transcription_response"
  | "image_response"
  | "speech_response"
  | "decision_response"
  | "streaming_chunk"
  | "speech_chunk"
  | "model_spec"
  | "model_info"
  | "llm_provider_error";

/** Reads `json` and writes it; what was written must read back as an equal value. */
function rewrite<T>(json: unknown, read: (value: unknown) => T, write: (value: T) => unknown): unknown {
  const value = read(json);
  const written: unknown = JSON.parse(JSON.stringify(write(value)));
  const again = read(written);
  if (!isDeepStrictEqual(again, value)) {
    throw new Error(`${inspect(value)} reads back as ${inspect(again)}`);
  }
  return written;
}

function rewriteJsonForm(type: JsonFormType, json: unknown): unknown {
  switch (type) {
    case "llm_request":
      return rewrite(json, parseLlmRequest, requestToJson);
    case "embedding_request":
      return rewrite(json, parseEmbeddingRequest, embeddingRequestToJson);
    case "transcription_request":
      return rewrite(json, parseTranscriptionRequest, transcriptionRequestToJson);
    case "image_request":
      return rewrite(json, parseImageRequest, imageRequestToJson);
    case "speech_request":
      return rewrite(json, parseSpeechRequest, speechRequestToJson);
    case "decision_request":
      return rewrite(json, parseDecisionRequest, decisionRequestToJson);
    case "llm_response":
      return rewrite(json, parseLlmResponse, responseToJson);
    case "embedding_response":
      return rewrite(json, parseEmbeddingResponse, embeddingResponseToJson);
    case "transcription_response":
      return rewrite(json, parseTranscriptionResponse, transcriptionResponseToJson);
    case "image_response":
      return rewrite(json, parseImageResponse, imageResponseToJson);
    case "speech_response":
      return rewrite(json, parseSpeechResponse, speechResponseToJson);
    case "decision_response":
      return rewrite(json, parseDecisionResponse, decisionResponseToJson);
    case "streaming_chunk":
      return rewrite(json, parseStreamingChunk, streamingChunkToJson);
    case "speech_chunk":
      return rewrite(json, parseSpeechChunk, speechChunkToJson);
    case "model_spec":
      return rewrite(json, parseModelSpec, modelSpecToJson);
    case "model_info":
      return rewrite(json, parseModelInfo, modelInfoToJson);
    case "llm_provider_error":
      return JSON.parse(JSON.stringify(new LlmClientError(json as LlmProviderError)));
    default:
      return assertNever(type, "unknown type in json-forms.json");
  }
}

function runJsonFormVectors(passed: string[], failed: string[]): void {
  const doc = loadJson(join(REPO_ROOT, "tck/vectors/json-forms.json")) as {
    cases: Array<{ id: string; type: JsonFormType; json: unknown; written?: unknown; expected: { ok: boolean } }>;
  };
  for (const c of doc.cases) {
    let problem: string | undefined;
    try {
      const written = rewriteJsonForm(c.type, c.json);
      if (!c.expected.ok) {
        problem = `read, and wrote ${JSON.stringify(written)}`;
      } else if (!deepEqual(written, c.written ?? c.json)) {
        problem = `wrote ${JSON.stringify(written)}`;
      }
    } catch (err) {
      if (c.expected.ok) {
        problem = String(err);
      } else if (!(err instanceof LlmClientError) || err.kind !== "configuration") {
        throw err;
      }
    }
    if (problem === undefined) {
      passed.push(c.id);
    } else {
      console.error(`FAIL ${c.id}: ${problem}`);
      failed.push(c.id);
    }
  }
}

interface CassetteReplayStep {
  op: "dispatch" | "dispatch_stream" | "list_models" | "embedder" | "decider" | "close";
  request?: unknown;
  cancelled?: boolean;
  expected_absent?: boolean;
  expected_response?: unknown;
  expected_error?: Record<string, unknown>;
}

/**
 * Cassette replay cases (spec §6.4): the cassette is loaded from its JSON form, then each step runs
 * against a ReplayProvider.
 */
async function runCassetteReplayVectors(passed: string[], failed: string[]): Promise<void> {
  const doc = loadJson(join(REPO_ROOT, "tck/vectors/cassette-digest.json")) as {
    cases: Array<{
      id: string;
      provider_kind?: ProviderKind;
      cassette?: unknown;
      expected_refused?: boolean;
      steps?: CassetteReplayStep[];
    }>;
  };
  for (const c of doc.cases) {
    if (c.cassette === undefined) {
      continue;
    }
    try {
      await runCassetteReplayCase(
        c.provider_kind!,
        c.cassette,
        c.expected_refused === true,
        c.steps,
      );
      passed.push(c.id);
    } catch (err) {
      console.error(`FAIL ${c.id}: ${err instanceof Error ? err.message : inspect(err)}`);
      failed.push(c.id);
    }
  }
}

async function runCassetteReplayCase(
  kind: ProviderKind,
  cassette: unknown,
  refused: boolean,
  steps: CassetteReplayStep[] | undefined,
): Promise<void> {
  if (refused) {
    try {
      ReplayProvider.fromCassette(kind, cassette as LlmCassette);
    } catch (err) {
      if (err instanceof LlmClientError && err.kind === "configuration") {
        return;
      }
      throw err;
    }
    throw new Error("cassette loaded, expected a refusal");
  }
  const replayer = ReplayProvider.fromCassette(kind, cassette as LlmCassette);
  for (const [i, step] of (steps ?? []).entries()) {
    if (step.op === "close") {
      replayer.close();
      continue;
    }
    if (step.op === "embedder") {
      const { embedder }: Provider = replayer;
      if ((embedder === undefined) !== step.expected_absent) {
        throw new Error(`step ${i}: expected ${JSON.stringify(step)}`);
      }
      continue;
    }
    if (step.op === "decider") {
      const { decider }: Provider = replayer;
      if ((decider === undefined) !== step.expected_absent) {
        throw new Error(`step ${i}: expected ${JSON.stringify(step)}`);
      }
      continue;
    }
    const ac = new AbortController();
    if (step.cancelled === true) {
      ac.abort();
    }
    let got: LlmResponse | undefined;
    try {
      switch (step.op) {
        case "dispatch":
          got = await replayer.chat.dispatch(parseLlmRequest(step.request), ac.signal);
          break;
        case "dispatch_stream":
          await replayer.chat.dispatchStream(parseLlmRequest(step.request), ac.signal);
          break;
        case "list_models":
          await replayer.listModels(ac.signal);
          break;
        default:
          assertNever(step.op);
      }
    } catch (err) {
      const exp = step.expected_error;
      if (!(err instanceof LlmClientError) || exp === undefined) {
        throw new Error(`step ${i}: failed with ${inspect(err)}, expected ${JSON.stringify(step)}`);
      }
      try {
        checkError(err, exp);
      } catch (mismatch) {
        throw new Error(`step ${i}: ${(mismatch as Error).message}`);
      }
      continue;
    }
    if (got === undefined || step.expected_response === undefined) {
      throw new Error(`step ${i}: succeeded, expected ${JSON.stringify(step)}`);
    }
    if (!deepEqual(got, step.expected_response)) {
      throw new Error(
        `step ${i}: response\ngot: ${JSON.stringify(got)}\nexp: ${JSON.stringify(step.expected_response)}`,
      );
    }
  }
}

/** `decisions.json` (spec §7.6, §8.1): the rules of a decision request and the reading of an answer. */
function runDecisionVectors(passed: string[], failed: string[]): void {
  const path = join(REPO_ROOT, "tck/vectors/decisions.json");
  const doc = loadJson(path) as { cases: Array<Record<string, unknown> & { id: string }> };
  // A body is sent as the file writes it: `12.0` stays `12.0`, which a count refuses (spec §7).
  const { rawJSON } = JSON as unknown as { rawJSON(text: string): unknown };
  const written = JSON.parse(
    readFileSync(path, "utf8"),
    (_key: string, value: unknown, context?: { source?: string }) =>
      typeof value === "number" ? rawJSON(context!.source!) : value,
  ) as { cases: Array<{ body_json?: unknown }> };
  for (const [i, c] of doc.cases.entries()) {
    try {
      runDecisionCase(c, written.cases[i]!.body_json);
      passed.push(c.id);
    } catch (err) {
      console.error(`FAIL ${c.id}: ${err instanceof Error ? err.message : inspect(err)}`);
      failed.push(c.id);
    }
  }
}

function runDecisionCase(c: Record<string, unknown>, writtenBody: unknown): void {
  const request = parseDecisionRequest(c["request"]);
  const exp = c["expected"] as { ok: boolean; response?: unknown; error?: Record<string, unknown> };
  let got: DecisionResponse | undefined;
  try {
    switch (c["operation"]) {
      case "check_decision_request":
        checkDecisionRequest(request, decisionCapabilitiesFrom(c["capabilities"]));
        break;
      case "parse_decision": {
        const body =
          typeof c["body_text"] === "string" ? c["body_text"] : JSON.stringify(writtenBody);
        got = parseDecision(
          c["provider_kind"] as ProviderKind,
          request,
          new TextEncoder().encode(body),
        );
        break;
      }
      default:
        throw new Error(`unknown operation ${String(c["operation"])}`);
    }
  } catch (err) {
    if (!(err instanceof LlmClientError) || exp.ok) {
      throw err;
    }
    const { kind, model } = exp.error ?? {};
    if (err.kind !== kind || (model !== undefined && (err.error as { model?: string }).model !== model)) {
      throw new Error(`error ${JSON.stringify(err.error)}, expected ${JSON.stringify(exp.error)}`);
    }
    return;
  }
  if (!exp.ok) {
    throw new Error(`succeeded, expected ${JSON.stringify(exp.error)}`);
  }
  if (exp.response !== undefined && !deepEqual(got, exp.response)) {
    throw new Error(`response\ngot: ${JSON.stringify(got)}\nexp: ${JSON.stringify(exp.response)}`);
  }
}

/** The JSON form of `DecisionCapabilities`, with `question_types` as a list. */
function decisionCapabilitiesFrom(value: unknown): DecisionCapabilities {
  const v = value as Record<string, unknown>;
  const types = v["question_types"] as unknown[];
  return {
    question_types: new Set(
      types.map((t) => {
        const found = ALL_QUESTION_TYPES.find((known) => known === t);
        if (found === undefined) {
          throw new Error(`unknown question type ${String(t)}`);
        }
        return found;
      }),
    ),
    yes_no_definitions: v["yes_no_definitions"] === true,
    state_json: v["state_json"] === true,
    state_parts: v["state_parts"] === true,
    refusal: v["refusal"] === true,
  };
}

function runResponseHelperVectors(passed: string[], failed: string[]): void {
  const doc = loadJson(join(REPO_ROOT, "tck/vectors/response-helpers.json")) as {
    cases: Array<{
      id: string;
      response: unknown;
      expected: {
        text?: string;
        thinking?: string;
        tool_uses?: unknown[];
        container_id?: string | null;
      assistant_message?: unknown;
        parse_json?: {
          outcome: string;
          value?: unknown;
          error_kind?: string;
        };
      };
    }>;
  };

  for (const c of doc.cases) {
    const resp = parseLlmResponse(c.response);
    let ok = true;

    if (c.expected.text !== undefined && responseText(resp) !== c.expected.text) {
      console.error(c.id, "text mismatch:", responseText(resp), c.expected.text);
      ok = false;
    }
    if (
      c.expected.container_id !== undefined &&
      (responseContainerId(resp) ?? null) !== c.expected.container_id
    ) {
      console.error(c.id, "container_id mismatch:", responseContainerId(resp));
      ok = false;
    }
    if (c.expected.thinking !== undefined && responseThinking(resp) !== c.expected.thinking) {
      console.error(c.id, "thinking mismatch:", responseThinking(resp), c.expected.thinking);
      ok = false;
    }
    if (c.expected.tool_uses !== undefined) {
      const expTools = c.expected.tool_uses.map(parseContentBlock);
      const gotTools = responseToolUses(resp);
      if (!deepEqual(gotTools, expTools)) {
        console.error(c.id, "tool_uses mismatch:", gotTools, expTools);
        ok = false;
      }
    }
    if (c.expected.assistant_message !== undefined) {
      const expMsg = parseMessage(c.expected.assistant_message);
      const gotMsg = toAssistantMessage(resp);
      if (!deepEqual(gotMsg, expMsg)) {
        console.error(c.id, "assistant_message mismatch:", gotMsg, expMsg);
        ok = false;
      }
    }
    if (c.expected.parse_json !== undefined) {
      const pj = c.expected.parse_json;
      if (pj.outcome === "ok") {
        try {
          const parsed = responseParseJson(resp);
          if (!deepEqual(parsed, pj.value)) {
            console.error(c.id, "parse_json value mismatch:", parsed, pj.value);
            ok = false;
          }
        } catch (err) {
          console.error(c.id, "parse_json unexpected error:", err);
          ok = false;
        }
      } else if (pj.outcome === "error") {
        try {
          const parsed = responseParseJson(resp);
          console.error(c.id, "parse_json expected error, got:", parsed);
          ok = false;
        } catch (err) {
          if (!(err instanceof LlmClientError) || err.kind !== pj.error_kind) {
            console.error(c.id, "parse_json error mismatch:", err, pj.error_kind);
            ok = false;
          }
        }
      } else {
        ok = false;
      }
    }

    if (ok) {
      passed.push(c.id);
    } else {
      failed.push(c.id);
    }
  }
}

function runMessageHelperVectors(passed: string[], failed: string[]): void {
  const doc = loadJson(join(REPO_ROOT, "tck/vectors/message-helpers.json")) as {
    cases: Array<{
      id: string;
      op: string;
      tool_use_id?: string;
      output?: string;
      blocks?: unknown[];
      expected: {
        outcome: string;
        message?: unknown;
        error?: { kind: string };
      };
    }>;
  };

  for (const c of doc.cases) {
    let ok = false;
    try {
      let msg;
      if (c.op === "tool_result") {
        msg = toolResultMessage(c.tool_use_id!, c.output!);
      } else if (c.op === "tool_error") {
        msg = toolErrorMessage(c.tool_use_id!, c.output!);
      } else if (c.op === "tool_results") {
        const blocks = (c.blocks ?? []).map(parseContentBlock) as Extract<
          ContentBlock,
          { kind: "tool_result" }
        >[];
        msg = toolResultsMessage(blocks);
      } else {
        throw new Error(`unknown message-helper op '${c.op}'`);
      }
      if (c.expected.outcome === "ok") {
        const expMsg = parseMessage(c.expected.message);
        ok = deepEqual(msg, expMsg);
        if (!ok) {
          console.error(c.id, "message mismatch:", msg, expMsg);
        }
      }
    } catch (err) {
      if (c.expected.outcome === "error") {
        const expKind = c.expected.error?.kind;
        ok =
          err instanceof LlmClientError &&
          (expKind === undefined || err.error.kind === expKind);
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

/** Records every event for the `expected.observer` assertions (spec §6.5). */
class Recorder implements LlmObserver {
  readonly attempts: AttemptEndEvent[] = [];
  readonly calls: CallEndEvent[] = [];
  onAttemptEnd(event: AttemptEndEvent): void {
    this.attempts.push(event);
  }
  onCallEnd(event: CallEndEvent): void {
    this.calls.push(event);
  }
}

/** An observer whose every callback fails: the call's result must not change. */
const FAULTY_OBSERVER: LlmObserver = {
  onAttemptEnd(): void {
    throw new Error("faulty observer");
  },
  onCallEnd(): void {
    throw new Error("faulty observer");
  },
};

function isSubset(expected: unknown, actual: unknown): boolean {
  if (
    typeof expected === "object" &&
    expected !== null &&
    !Array.isArray(expected) &&
    typeof actual === "object" &&
    actual !== null &&
    !Array.isArray(actual)
  ) {
    const a = actual as Record<string, unknown>;
    return Object.entries(expected).every(([k, v]) => k in a && isSubset(v, a[k]));
  }
  return deepEqual(expected, actual);
}

/** Whether an event has one of `fields` that its case does not state: an unexpected one fails the case. */
function hasUnstated(expected: unknown, actual: object, fields: readonly string[]): boolean {
  const want = expected as Record<string, unknown>;
  const got = actual as Record<string, unknown>;
  return fields.some((f) => !(f in want) && got[f] !== undefined);
}

/** Whether the event has exactly the `usage` that the case states, and none when it states neither that nor `has_usage`. */
function hasUsageOf(expected: Record<string, unknown>, usage: TokenUsage | undefined): boolean {
  if ("usage" in expected) {
    return deepEqual(expected["usage"], usage);
  }
  return "has_usage" in expected || usage === undefined;
}

function checkObserver(
  recorder: Recorder,
  expected: Record<string, unknown>,
  secret: string | undefined,
): void {
  const obs = expected["observer"] as Record<string, unknown> | undefined;
  if (obs === undefined) {
    return;
  }
  const expAttempts = (obs["attempts"] as unknown[] | undefined) ?? [];
  if (recorder.attempts.length !== expAttempts.length) {
    throw new Error(
      `observer: expected ${expAttempts.length} attempt events, got ${recorder.attempts.length}: ${JSON.stringify(recorder.attempts)}`,
    );
  }
  expAttempts.forEach((exp, i) => {
    const event = recorder.attempts[i]!;
    const got = { ...event, has_queued_ms: event.queued_ms !== undefined };
    // safe_headers is compared exactly: a header outside the allowlist must be absent (§6.3).
    const want = exp as Record<string, unknown>;
    const headersDiffer =
      "safe_headers" in want &&
      !deepEqual(want["safe_headers"], (got as unknown as Record<string, unknown>)["safe_headers"]);
    if (headersDiffer || hasUnstated(exp, got, ["http_status", "retry"]) || !isSubset(exp, got)) {
      throw new Error(
        `observer: attempt[${i}] mismatch\ngot: ${JSON.stringify(got)}\nexp: ${JSON.stringify(exp)}`,
      );
    }
  });
  if (recorder.calls.length !== 1) {
    throw new Error(`observer: expected exactly one call event, got ${recorder.calls.length}`);
  }
  for (const attempt of recorder.attempts) {
    if (attempt.call_id !== recorder.calls[0]!.call_id) {
      throw new Error("observer: an attempt event's call_id differs from the call event's");
    }
  }
  const call = {
    ...recorder.calls[0]!,
    has_ttft: recorder.calls[0]!.ttft_ms !== undefined,
    has_usage: recorder.calls[0]!.usage !== undefined,
  };
  const expCall = obs["call_end"];
  if (
    expCall !== undefined &&
    (hasUnstated(expCall, call, ["error_kind", "timeout_phase"]) ||
      !hasUsageOf(expCall as Record<string, unknown>, call.usage) ||
      !isSubset(expCall, call))
  ) {
    throw new Error(
      `observer: call_end mismatch\ngot: ${JSON.stringify(call)}\nexp: ${JSON.stringify(expCall)}`,
    );
  }
  if (secret !== undefined && JSON.stringify([recorder.attempts, recorder.calls]).includes(secret)) {
    throw new Error("observer: an event carries the credential");
  }
}

/**
 * A caller's own policy (spec §8.2): returns the scripted decisions in order, then `stop`, and records
 * every context it receives and the call of every `onSuccess`.
 */
class ScriptedPolicy implements RetryPolicy {
  readonly contexts: unknown[] = [];
  readonly successes: unknown[] = [];
  readonly #decisions: RetryDecision[];

  constructor(decisions: RetryDecision[]) {
    this.#decisions = decisions;
  }

  decide(context: RetryContext): RetryDecision {
    this.contexts.push({
      operation: context.operation,
      provider: context.provider,
      provider_kind: context.provider_kind,
      ...(context.model !== undefined ? { model: context.model } : {}),
      attempt: context.attempt,
      error: errorProjection(context.error),
      ...(context.retry_after_ms !== undefined ? { retry_after_ms: context.retry_after_ms } : {}),
    });
    return this.#decisions.shift() ?? { kind: "stop" };
  }

  onSuccess(info: CallInfo): void {
    this.successes.push({
      operation: info.operation,
      provider: info.provider,
      provider_kind: info.provider_kind,
      ...(info.model !== undefined ? { model: info.model } : {}),
    });
  }
}

/** The text of a file of `tck/tls`. */
function tlsFile(name: string): string {
  return readFileSync(join(REPO_ROOT, "tck/tls", name), "utf8");
}

/** Answers the `traceContext` callback from the scenario, one item for each HTTP attempt (spec §6.7). */
class ScriptedTraceContext {
  readonly #answers: Array<TraceContext | null | "fail">;
  #extraCalls = 0;

  constructor(answers: ReadonlyArray<TraceContext | null | "fail">) {
    this.#answers = [...answers];
  }

  next(): TraceContext | null {
    const answer = this.#answers.shift();
    if (answer === undefined) {
      this.#extraCalls += 1;
      return null;
    }
    if (answer === "fail") {
      throw new Error("the scenario makes the callback fail");
    }
    return answer;
  }

  /** The callback is asked once for each attempt, no more and no less. */
  check(): void {
    if (this.#answers.length + this.#extraCalls > 0) {
      throw new Error(`trace_context: ${this.#answers.length} answers left, ${this.#extraCalls} calls too many`);
    }
  }
}

/** A limiter that admits every attempt, after `waitMs`, and records each acquire and release (spec §8.2). */
class RecordingLimiter implements Limiter {
  readonly events: unknown[] = [];
  readonly #waitMs: number;

  constructor(waitMs = 0) {
    this.#waitMs = waitMs;
  }

  async acquire(info: CallInfo, signal?: AbortSignal): Promise<Permit> {
    this.events.push({
      acquire: {
        operation: info.operation,
        provider: info.provider,
        provider_kind: info.provider_kind,
        ...(info.model !== undefined ? { model: info.model } : {}),
      },
    });
    if (this.#waitMs > 0) {
      await sleep(this.#waitMs, undefined, signal !== undefined ? { signal } : {}).catch(() => {
        throw LlmClientError.cancelled();
      });
    }
    return {
      release: (outcome: AttemptOutcome): void => {
        let error: Record<string, unknown> | undefined;
        if (outcome.error !== undefined) {
          const { retry_after_seconds: _seconds, phase: _phase, ...rest } = errorProjection(
            outcome.error,
          );
          error = rest;
        }
        this.events.push({
          release: {
            ...(outcome.usage !== undefined ? { usage: outcome.usage } : {}),
            ...(outcome.http_status !== undefined ? { http_status: outcome.http_status } : {}),
            ...(error !== undefined ? { error } : {}),
            ...(outcome.retry_after_ms !== undefined
              ? { retry_after_ms: outcome.retry_after_ms }
              : {}),
          },
        });
      },
    };
  }
}

/**
 * `expected.policy_contexts`, `expected.policy_successes` and `expected.limiter_events` (spec §8.2), each
 * compared exactly.
 */
function checkRetryParts(
  expected: Record<string, unknown>,
  policy: ScriptedPolicy | undefined,
  limiter: RecordingLimiter | undefined,
): void {
  const expContexts = expected["policy_contexts"];
  if (expContexts !== undefined) {
    if (policy === undefined) {
      throw new Error("policy_contexts without a scripted policy");
    }
    if (!deepEqual(policy.contexts, expContexts)) {
      throw new Error(
        `policy_contexts mismatch\ngot: ${JSON.stringify(policy.contexts)}\nexp: ${JSON.stringify(expContexts)}`,
      );
    }
  }
  const expSuccesses = expected["policy_successes"];
  if (expSuccesses !== undefined) {
    if (policy === undefined) {
      throw new Error("policy_successes without a scripted policy");
    }
    if (!deepEqual(policy.successes, expSuccesses)) {
      throw new Error(
        `policy_successes mismatch\ngot: ${JSON.stringify(policy.successes)}\nexp: ${JSON.stringify(expSuccesses)}`,
      );
    }
  }
  const expEvents = expected["limiter_events"];
  if (expEvents !== undefined) {
    if (limiter === undefined) {
      throw new Error("limiter_events without a recording limiter");
    }
    if (!deepEqual(limiter.events, expEvents)) {
      throw new Error(
        `limiter_events mismatch\ngot: ${JSON.stringify(limiter.events)}\nexp: ${JSON.stringify(expEvents)}`,
      );
    }
  }
}

/** The text form of RFC 9562 section 4. */
const UUID_TEXT = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

/**
 * `exp` with each received id in the place of the `{ minted: prefix }` that stands for it, when it is the prefix
 * and a UUID, and those ids listed in `minted` (spec §8.2).
 */
function fillMinted(exp: unknown, got: unknown, minted: string[]): unknown {
  if (Array.isArray(exp)) {
    const items: unknown[] = Array.isArray(got) ? got : [];
    return exp.map((item, i) => fillMinted(item, items[i], minted));
  }
  if (typeof exp !== "object" || exp === null) {
    return exp;
  }
  const received = (typeof got === "object" && got !== null ? got : {}) as Record<string, unknown>;
  return Object.fromEntries(
    Object.entries(exp).map(([key, field]: [string, unknown]) => {
      const id = received[key];
      const prefix =
        key === "id" && typeof field === "object" && field !== null && "minted" in field
          ? field.minted
          : undefined;
      if (
        typeof prefix === "string" &&
        typeof id === "string" &&
        id.startsWith(prefix) &&
        UUID_TEXT.test(id.slice(prefix.length))
      ) {
        minted.push(id);
        return [key, id];
      }
      return [key, fillMinted(field, id, minted)];
    }),
  );
}

/**
 * A chat case's expectation with its minted ids filled in: all different, and the same in the chunks and the
 * response of a stream.
 */
function withMintedIds(
  exp: Record<string, unknown>,
  chunks: readonly StreamingChunk[],
  response: LlmResponse | undefined,
): Record<string, unknown> {
  const streamed: string[] = [];
  const answered: string[] = [];
  const filled = { ...exp };
  if (exp["chunks"] !== undefined) {
    filled["chunks"] = fillMinted(exp["chunks"], chunks, streamed);
  }
  if (exp["response"] !== undefined && response !== undefined) {
    filled["response"] = fillMinted(exp["response"], response, answered);
    if (chunks.length > 0 && !deepEqual(streamed, answered)) {
      throw new Error(`minted ids of the chunks ${String(streamed)}, of the response ${String(answered)}`);
    }
  }
  for (const ids of [streamed, answered]) {
    if (new Set(ids).size !== ids.length) {
      throw new Error(`a minted id twice: ${String(ids)}`);
    }
  }
  return filled;
}

/** The kind of a refusal and every field the case states with it. */
function checkError(caughtErr: LlmClientError, expErr: Record<string, unknown>): void {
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
      if (e.status !== expErr["status"]) {
        throw new Error(`status mismatch: got ${e.status}, exp ${expErr["status"]}`);
      }
      if (typeof expErr["detail"] === "string" && e.detail !== expErr["detail"]) {
        throw new Error(`detail mismatch: got ${JSON.stringify(e.detail)}, exp ${JSON.stringify(expErr["detail"])}`);
      }
      break;
    case "upstream_timeout":
      if (typeof expErr["phase"] === "string" && e.phase !== expErr["phase"]) {
        throw new Error(`phase mismatch: got ${e.phase}, exp ${expErr["phase"]}`);
      }
      break;
    case "filtered":
      if (!deepEqual(e.reason, expErr["reason"])) {
        throw new Error(
          `reason mismatch: got ${JSON.stringify(e.reason)}, exp ${JSON.stringify(expErr["reason"])}`,
        );
      }
      break;
    case "rate_limited":
      if (typeof expErr["reason"] === "string" && e.reason !== expErr["reason"]) {
        throw new Error(`reason mismatch: got ${e.reason}, exp ${expErr["reason"]}`);
      }
      if (e.retry_after_seconds !== expErr["retry_after_seconds"]) {
        throw new Error(
          `retry_after_seconds mismatch: got ${String(e.retry_after_seconds)}, exp ${String(expErr["retry_after_seconds"])}`,
        );
      }
      // A case with a provider text states it.
      if (e.message !== expErr["message"]) {
        throw new Error(`message mismatch: got ${String(e.message)}, exp ${String(expErr["message"])}`);
      }
      break;
    case "status":
      if (e.status !== expErr["status"]) {
        throw new Error(`status mismatch: got ${e.status}, exp ${expErr["status"]}`);
      }
      if (typeof expErr["message"] === "string" && e.message !== expErr["message"]) {
        throw new Error(`message mismatch: got ${JSON.stringify(e.message)}, exp ${JSON.stringify(expErr["message"])}`);
      }
      break;
    case "configuration":
      if (typeof expErr["message"] === "string" && e.message !== expErr["message"]) {
        throw new Error(`message mismatch: got ${JSON.stringify(e.message)}, exp ${JSON.stringify(expErr["message"])}`);
      }
      break;
    case "cancelled":
    case "parse":
    case "http":
    case "internal":
      break;
    default:
      assertNever(e);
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
    base_url: baseUrl,
    ...(typeof profV["api_version"] === "string" ? { api_version: profV["api_version"] } : {}),
    ...(typeof profV["deployment"] === "string" ? { deployment: profV["deployment"] } : {}),
    ...(profV["reasoning_field"] !== undefined
      ? { reasoning_field: profV["reasoning_field"] as ReasoningField }
      : {}),
  });

  const credRaw = sc["credential"];
  const credential =
    credRaw !== undefined && credRaw !== null
      ? parseCredentialFixture(credRaw as Record<string, unknown>)
      : null;

  let chatCapabilitiesOverride: Set<ChatCapability> | undefined;
  if (Array.isArray(profV["chat_capabilities_override"])) {
    chatCapabilitiesOverride = new Set(
      (profV["chat_capabilities_override"] as unknown[]).map(parseChatCapability),
    );
  }

  let cancelAfterMs: number | undefined;
  const co = sc["client_options"] as Record<string, unknown> | undefined;
  let retryPolicy: RetryPolicy | undefined;
  let scriptedPolicy: ScriptedPolicy | undefined;
  const policyV = co?.["retry_policy"] as Record<string, unknown> | undefined;
  if (policyV !== undefined) {
    if (policyV["kind"] === "scripted") {
      scriptedPolicy = new ScriptedPolicy((policyV["decisions"] as unknown[]).map(decisionFrom));
      retryPolicy = scriptedPolicy;
    } else {
      retryPolicy = buildShippedPolicy(policyV);
    }
  }
  let limiter: Limiter | undefined;
  let recordingLimiter: RecordingLimiter | undefined;
  const limiterV = co?.["limiter"] as Record<string, unknown> | undefined;
  if (limiterV !== undefined) {
    switch (limiterV["kind"]) {
      case "recording":
        recordingLimiter = new RecordingLimiter(Number(limiterV["wait_ms"] ?? 0));
        limiter = recordingLimiter;
        break;
      case "aimd": {
        const { kind: _kind, ...params } = limiterV;
        limiter = new AimdLimiter(aimdParamsFrom(params));
        break;
      }
      default:
        throw new Error(`unknown limiter kind ${String(limiterV["kind"])}`);
    }
  }
  const trustAnchors = co?.["trust_anchors"] as string[] | undefined;
  const identityFiles = co?.["client_identity"] as
    | { certificate_chain: string; private_key: string }
    | undefined;
  const clientIdentity =
    identityFiles &&
    ClientIdentity.fromPem(tlsFile(identityFiles.certificate_chain), tlsFile(identityFiles.private_key));
  const traceAnswers = co?.["trace_context"] as Array<TraceContext | null | "fail"> | undefined;
  const traceContexts = traceAnswers && new ScriptedTraceContext(traceAnswers);
  const opts: ClientOptions = {
    ...(trustAnchors !== undefined ? { trustAnchorsPem: trustAnchors.map(tlsFile).join("") } : {}),
    ...(clientIdentity !== undefined ? { clientIdentity } : {}),
    ...(traceContexts !== undefined ? { traceContext: () => traceContexts.next() } : {}),
    ...(chatCapabilitiesOverride !== undefined ? { chatCapabilitiesOverride } : {}),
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
    ...(retryPolicy !== undefined ? { retryPolicy } : {}),
    ...(limiter !== undefined ? { limiter } : {}),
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
  // drop_after_ms: TypeScript's native task cancellation is its AbortSignal.
  if (typeof sc["drop_after_ms"] === "number") {
    cancelAfterMs = sc["drop_after_ms"];
  }

  const recorder = new Recorder();
  const expectedBlock = sc["expected"] as Record<string, unknown>;
  const credFields = (credRaw ?? {}) as Record<string, unknown>;
  const secret = [credFields["key"], credFields["token"], credFields["access_token"]].find(
    (v) => typeof v === "string",
  );
  let observer: LlmObserver | undefined;
  if (sc["faulty_observer"] === true) {
    observer = FAULTY_OBSERVER;
  } else if (expectedBlock["observer"] !== undefined) {
    observer = recorder;
  }
  const provider = createProvider(profile, credential, {
    ...opts,
    ...(observer !== undefined ? { observer } : {}),
  });
  const mode = String(sc["mode"]);

  const ac = new AbortController();
  let cancelTimer: ReturnType<typeof setTimeout> | undefined;
  if (cancelAfterMs !== undefined) {
    if (cancelAfterMs === 0) {
      ac.abort();
    } else {
      cancelTimer = setTimeout(() => ac.abort(), cancelAfterMs);
    }
  }

  let closeTimer: ReturnType<typeof setTimeout> | undefined;
  // Taken before the provider is closed: closing must end it too.
  const { embedder, transcriber, imageGenerator, speechGenerator, decider } = provider;
  const closeAfterMs = co?.["close_after_ms"];
  const close = (): void => {
    for (let i = 0; i < Number(co?.["close_times"] ?? 1); i++) {
      provider.close();
    }
  };
  if (closeAfterMs === 0) {
    close();
  } else if (typeof closeAfterMs === "number") {
    closeTimer = setTimeout(close, closeAfterMs);
  }

  const mcpCloseTimers: ReturnType<typeof setTimeout>[] = [];
  const received: StreamingChunk[] = [];
  let abandoned = false;
  let response: LlmResponse | undefined;
  let models: readonly ModelInfo[] | undefined;
  let embedded: EmbeddingResponse | undefined;
  let transcribed: TranscriptionResponse | undefined;
  let drawn: ImageResponse | undefined;
  let spoken: SpeechResponse | undefined;
  let decided: DecisionResponse | undefined;
  const heard: SpeechChunk[] = [];
  let caughtErr: LlmClientError | undefined;
  // An absent part makes no call; what the scenario left behind is checked all the same.
  const expectsAbsent = (sc["expected"] as Record<string, unknown>)["outcome"] === "absent";

  try {
    if (mode === "list_models") {
      models = await provider.listModels(ac.signal);
    } else if (mode === "embed") {
      if ((embedder === undefined) !== expectsAbsent) {
        throw new Error(`embedder there: ${embedder !== undefined}`);
      }
      embedded = await embedder?.embed(parseEmbeddingRequest(sc["request"]), ac.signal);
    } else if (mode === "transcribe") {
      if ((transcriber === undefined) !== expectsAbsent) {
        throw new Error(`transcriber there: ${transcriber !== undefined}`);
      }
      transcribed = await transcriber?.transcribe(parseTranscriptionRequest(sc["request"]), ac.signal);
    } else if (mode === "generate_image") {
      if ((imageGenerator === undefined) !== expectsAbsent) {
        throw new Error(`image generator there: ${imageGenerator !== undefined}`);
      }
      drawn = await imageGenerator?.generateImage(parseImageRequest(sc["request"]), ac.signal);
    } else if (mode === "generate_speech") {
      if ((speechGenerator === undefined) !== expectsAbsent) {
        throw new Error(`speech generator there: ${speechGenerator !== undefined}`);
      }
      spoken = await speechGenerator?.generateSpeech(parseSpeechRequest(sc["request"]), ac.signal);
    } else if (mode === "generate_speech_stream") {
      if (speechGenerator === undefined) {
        throw new Error("no speech generator");
      }
      const stream = await speechGenerator.generateSpeechStream(
        parseSpeechRequest(sc["request"]),
        ac.signal,
      );
      const abandonAfter = sc["abandon_after_chunks"];
      const iterator = stream[Symbol.asyncIterator]();
      while (true) {
        if (typeof abandonAfter === "number" && heard.length >= abandonAfter) {
          await iterator.return?.();
          abandoned = true;
          break;
        }
        const next = await iterator.next();
        if (next.done === true) {
          break;
        }
        heard.push(next.value);
      }
    } else if (mode === "decide") {
      if ((decider === undefined) !== expectsAbsent) {
        throw new Error(`decider there: ${decider !== undefined}`);
      }
      decided = await decider?.decide(parseDecisionRequest(sc["request"]), ac.signal);
    } else if (mode === "unary") {
      const { chat } = provider;
      if ((chat === undefined) !== expectsAbsent) {
        throw new Error(`chat there: ${chat !== undefined}`);
      }
      const request = withMcpAuthorization(
        parseLlmRequest(sc["request"]),
        sc["mcp_authorization"],
        mcpCloseTimers,
      );
      response = await chat?.dispatch(request, ac.signal);
    } else if (mode === "stream") {
      const request = withMcpAuthorization(
        parseLlmRequest(sc["request"]),
        sc["mcp_authorization"],
        mcpCloseTimers,
      );
      const stream = await provider.chat!.dispatchStream(request, ac.signal);
      if (typeof sc["pause_before_first_chunk_ms"] === "number") {
        await sleep(sc["pause_before_first_chunk_ms"]);
      }
      if (typeof sc["abandon_after_chunks"] === "number") {
        const iterator = stream[Symbol.asyncIterator]();
        for (let i = 0; i < sc["abandon_after_chunks"]; i++) {
          const next = await iterator.next();
          if (next.done === true) {
            throw new Error(`stream ended before ${sc["abandon_after_chunks"]} chunks`);
          }
          received.push(next.value);
        }
        await iterator.return?.();
        abandoned = true;
      } else {
        // pause_after_first_chunk_ms: the consumer stops pulling for that long after the first chunk.
        const pauseMs = sc["pause_after_first_chunk_ms"];
        const consumed =
          typeof pauseMs === "number"
            ? (async function* () {
                let first = true;
                for await (const chunk of stream) {
                  yield chunk;
                  if (first) {
                    first = false;
                    await new Promise((resolve) => setTimeout(resolve, pauseMs));
                  }
                }
              })()
            : stream;
        response = await collectStream(consumed, (chunk) => {
          received.push(chunk);
          if (received.length === sc["cancel_after_chunks"]) {
            ac.abort();
          }
        });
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
    clearTimeout(closeTimer);
    mcpCloseTimers.forEach(clearTimeout);
    if (cancelTimer !== undefined) {
      clearTimeout(cancelTimer);
    }
    provider.close();
    credential?.close();
    clientIdentity?.close();
  }

  const exp = withMintedIds(sc["expected"] as Record<string, unknown>, received, response);
  // Exactly the chunks the caller received, before an error too; a case without any says so by
  // leaving `expected.chunks` out.
  const expChunks = ((exp["chunks"] as unknown[] | undefined) ?? []).map(parseStreamingChunk);
  if (!deepEqual(received, expChunks)) {
    throw new Error(
      `chunks mismatch\ngot: ${JSON.stringify(received)}\nexp: ${JSON.stringify(expChunks)}`,
    );
  }
  // The pieces a reader gets from a body depend on the transport (spec §8.2): adjacent audio of one
  // media type is joined before it is compared.
  const joined: SpeechChunk[] = [];
  for (const chunk of heard) {
    const last = joined.at(-1);
    if (chunk.kind === "audio" && last?.kind === "audio" && last.media_type === chunk.media_type) {
      joined[joined.length - 1] = { ...last, data: Buffer.concat([last.data, chunk.data]) };
    } else {
      joined.push(chunk);
    }
  }
  const gotSpeech = joined.map(speechChunkToJson);
  const expSpeech = (exp["speech_chunks"] as unknown[] | undefined) ?? [];
  if (!deepEqual(gotSpeech, expSpeech)) {
    throw new Error(
      `speech chunks mismatch\ngot: ${JSON.stringify(gotSpeech)}\nexp: ${JSON.stringify(expSpeech)}`,
    );
  }
  const outcome = String(exp["outcome"]);
  if (abandoned !== (outcome === "abandoned")) {
    throw new Error(`expected outcome ${outcome}, abandoned: ${abandoned}`);
  }
  if (outcome === "abandoned") {
    // The stream was closed on purpose; there is no response to compare.
  } else if (outcome === "absent") {
    // The part of the provider the mode names is not there, checked above.
  } else if (outcome === "ok") {
    if (caughtErr !== undefined) {
      throw new Error(
        `expected ok, got error: ${caughtErr.message} (${JSON.stringify(caughtErr.error)})`,
      );
    }
    if (mode === "list_models") {
      const expModels = exp["models"];
      if (!Array.isArray(expModels)) {
        throw new Error("expected.models must be an array");
      }
      if (models === undefined || models.length !== expModels.length) {
        throw new Error(
          `model count mismatch: got ${String(models?.length)}, exp ${expModels.length}`,
        );
      }
      for (let i = 0; i < models.length; i++) {
        const actual = models[i]!;
        const expected = expModels[i] as Record<string, unknown>;
        if (actual.id !== expected["id"]) {
          throw new Error(
            `models[${i}].id mismatch: got '${actual.id}', exp '${String(expected["id"])}'`,
          );
        }
        const expDn =
          typeof expected["display_name"] === "string" ? expected["display_name"] : undefined;
        if (actual.display_name !== expDn) {
          throw new Error(
            `models[${i}].display_name mismatch: got ${String(actual.display_name)}, exp ${String(expDn)}`,
          );
        }
        const expCw =
          typeof expected["context_window"] === "number" ? expected["context_window"] : undefined;
        if (actual.context_window !== expCw) {
          throw new Error(
            `models[${i}].context_window mismatch: got ${String(actual.context_window)}, exp ${String(expCw)}`,
          );
        }
        const expMo =
          typeof expected["max_output"] === "number" ? expected["max_output"] : undefined;
        if (actual.max_output !== expMo) {
          throw new Error(
            `models[${i}].max_output mismatch: got ${String(actual.max_output)}, exp ${String(expMo)}`,
          );
        }
        for (const field of [
          "input_modalities",
          "output_modalities",
          "reasoning_efforts",
          "tool_use",
          "structured_outputs",
          "web_search",
          "code_execution",
        ] as const) {
          if (!deepEqual(actual[field], expected[field])) {
            throw new Error(
              `models[${i}].${field} mismatch: got ${JSON.stringify(actual[field])}, exp ${JSON.stringify(expected[field])}`,
            );
          }
        }
      }
    } else if (mode === "embed") {
      const got = { ...embedded, embeddings: embedded?.embeddings.map((v) => Array.from(v)) };
      if (!deepEqual(got, exp["embedding_response"])) {
        throw new Error(
          `embedding response mismatch\ngot: ${JSON.stringify(got)}\nexp: ${JSON.stringify(exp["embedding_response"])}`,
        );
      }
    } else if (mode === "generate_image") {
      const got = drawn && {
        ...drawn,
        images: drawn.images.map(({ media_type, data }) => ({
          media_type,
          data: Buffer.from(data).toString("base64"),
        })),
      };
      if (!deepEqual(got, exp["image_response"])) {
        throw new Error(
          `image response mismatch\ngot: ${JSON.stringify(got)}\nexp: ${JSON.stringify(exp["image_response"])}`,
        );
      }
    } else if (mode === "generate_speech") {
      const got = spoken && { ...spoken, audio: Buffer.from(spoken.audio).toString("base64") };
      if (!deepEqual(got, exp["speech_response"])) {
        throw new Error(
          `speech response mismatch\ngot: ${JSON.stringify(got)}\nexp: ${JSON.stringify(exp["speech_response"])}`,
        );
      }
    } else if (mode === "generate_speech_stream") {
      // The chunks, compared above, are the answer.
    } else if (mode === "decide") {
      if (!deepEqual(decided, exp["decision_response"])) {
        throw new Error(
          `decision response mismatch\ngot: ${JSON.stringify(decided)}\nexp: ${JSON.stringify(exp["decision_response"])}`,
        );
      }
    } else if (mode === "transcribe") {
      if (!deepEqual(transcribed, exp["transcription_response"])) {
        throw new Error(
          `transcription response mismatch\ngot: ${JSON.stringify(transcribed)}\nexp: ${JSON.stringify(exp["transcription_response"])}`,
        );
      }
    } else {
      // A case about something else (the limiter's events) may leave the response unstated.
      if (exp["response"] !== undefined) {
        const expResp = parseLlmResponse(exp["response"]);
        if (!deepEqual(response, expResp)) {
          throw new Error(
            `response mismatch\ngot: ${JSON.stringify(response, null, 2)}\nexp: ${JSON.stringify(expResp, null, 2)}`,
          );
        }
      }
    }
  } else if (outcome === "error") {
    if (caughtErr === undefined) {
      throw new Error(
        `expected error, got ok result: ${JSON.stringify(models ?? embedded ?? transcribed ?? drawn ?? decided ?? response)}`,
      );
    }
    checkError(caughtErr, exp["error"] as Record<string, unknown>);
  } else {
    throw new Error(`unknown expected outcome ${outcome}`);
  }

  checkObserver(recorder, expectedBlock, secret);
  checkRetryParts(expectedBlock, scriptedPolicy, recordingLimiter);
  traceContexts?.check();

  // Verify server-side outbound wire expectations (headers, query, body, exchange count).
  const verifyRes = await fetch(`${serverUrl}/__tck/session/${begin.session_id}/verify`, {
    method: "POST",
  });
  const verify = (await verifyRes.json()) as { ok?: boolean; errors?: unknown };
  if (verify.ok !== true) {
    throw new Error(`tck/server wire verification failed: ${JSON.stringify(verify)}`);
  }
}

/** How many of the scenarios that state a wait run side by side. */
const WAITING_SCENARIOS_AT_ONCE = 8;

/** A wait a scenario states: a delay of the server, a cancellation, a close, a limit that passes. */
const STATED_WAIT = /_ms":[1-9]/;

async function runWireSuites(
  serverUrl: string,
  passed: string[],
  failed: string[],
): Promise<void> {
  const wireDir = join(REPO_ROOT, "tck/wire");
  const files = readdirSync(wireDir)
    .filter((f) => f.endsWith(".json"))
    .sort();

  const scenarios = files.flatMap(
    (file) => (loadJson(join(wireDir, file)) as { scenarios: Array<Record<string, unknown>> }).scenarios,
  );
  const errors = new Map<string, unknown>();
  const run = async (queue: Iterable<Record<string, unknown>>): Promise<void> => {
    for (const sc of queue) {
      try {
        await executeWireScenario(serverUrl, sc);
      } catch (err) {
        errors.set(String(sc["id"]), err);
      }
    }
  };
  // The ones that wait run last, beside each other alone: a large body next to them would hold up their timers.
  const waits = (sc: Record<string, unknown>): boolean => STATED_WAIT.test(JSON.stringify(sc));
  await run(scenarios.filter((sc) => !waits(sc)));
  const waiting = scenarios.filter(waits).values();
  await Promise.all(Array.from({ length: WAITING_SCENARIOS_AT_ONCE }, () => run(waiting)));
  for (const sc of scenarios) {
    const id = String(sc["id"]);
    if (errors.has(id)) {
      const err = errors.get(id);
      console.error(`FAIL ${id}:`, err instanceof Error ? err.message : String(err));
      failed.push(id);
    } else {
      passed.push(id);
    }
  }
}

describe("@descoped/llm-client TCK conformance and hardening", () => {
  it("passes 100% of tck/manifest.json and verify_parity.py", async () => {
    const manifest = loadJson(join(REPO_ROOT, "tck/manifest.json")) as {
      suites: Array<{ cases: string[] }>;
    };
    const expectedTotal = manifest.suites.reduce((sum, s) => sum + s.cases.length, 0);

    const server = await TckServerGuard.start(REPO_ROOT, join(REPO_ROOT, "tck/wire"));
    const passed: string[] = [];
    const failed: string[] = [];
    const notApplicable: string[] = [];

    try {
      runProfileVectors(passed, failed);
      runCredentialVectors(passed, failed);
      runClientTlsVectors(passed, failed);
      runRoutingVectors(passed, failed);
      runReconcileVectors(passed, failed);
      runSseVectors(passed, failed);
      runAggregatorVectors(passed, failed);
      runSchemaVectors(passed, failed);
      runRetryVectors(passed, failed);
      runLimiterVectors(passed, failed);
      runSafeHeaderVectors(passed, failed, notApplicable);
      runCassetteVectors(passed, failed);
      runRequestDecodingVectors(passed, failed);
      runJsonFormVectors(passed, failed);
      runDecisionVectors(passed, failed);
      await runCassetteReplayVectors(passed, failed);
      runResponseHelperVectors(passed, failed);
      runMessageHelperVectors(passed, failed);
      await runWireSuites(server.baseUrl, passed, failed);
    } finally {
      await server.stop();
    }

    const reportPath = join(REPO_ROOT, "tck-report-ts.json");
    const report = {
      spec_version: "0.3",
      language: "ts",
      passed,
      failed,
      not_applicable: notApplicable,
    };
    writeFileSync(reportPath, `${JSON.stringify(report, null, 2)}\n`, "utf8");

    expect(failed).toEqual([]);
    expect(passed.length + notApplicable.length).toBe(expectedTotal);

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

  it("records a live call and replays it from the cassette", async () => {
    const server = await TckServerGuard.start(REPO_ROOT, join(REPO_ROOT, "tck/wire"));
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

      const liveResp = await recorder.chat!.dispatch(req);
      const cassette = recorder.toCassette("local-echo");
      using replayer = ReplayProvider.fromCassette("openai_compatible", cassette);
      const replayResp = await replayer.chat.dispatch(req);
      expect(replayResp).toEqual(liveResp);
      // Replay itself (FIFO, the miss, the refusals) is pinned by the cassette replay vectors.
    } finally {
      await server.stop();
    }
  });

  it("constructs all 8 direct vendor factories, fails closed on invalid input, and wipes secrets on close", async () => {
    expect(MAX_MODEL_LIST_PAGES).toBe(20);

    {
      using p1 = openai("sk-ok");
      expect(p1.kind()).toBe("openai");
      expect(p1.authMode()).toBe("api_key");

      using p2 = gemini("gem-ok");
      expect(p2.kind()).toBe("gemini");
      expect(p2.authMode()).toBe("api_key");

      using p3 = geminiVertex("demo-proj", "europe-west4", "ya29.tok");
      expect(p3.kind()).toBe("gemini");
      expect(p3.authMode()).toBe("gcp_adc");

      using p4 = anthropic("sk-ant");
      expect(p4.kind()).toBe("anthropic");
      expect(p4.authMode()).toBe("api_key");

      using p5 = openrouter("sk-or", { openrouterTitle: "Test App" });
      expect(p5.kind()).toBe("openrouter");
      expect(p5.authMode()).toBe("api_key");

      using p6 = openaiCompatible("http://127.0.0.1:11434");
      expect(p6.kind()).toBe("openai_compatible");
      expect(p6.authMode()).toBe("unspecified");

      using p6Key = openaiCompatible("https://compat.example.com", "sk-compat");
      expect(p6Key.kind()).toBe("openai_compatible");
      expect(p6Key.authMode()).toBe("api_key");

      using p7 = azureOpenai(
        "https://example.openai.azure.com",
        "gpt-6-luna",
        "2024-10-21",
        "az-key",
      );
      expect(p7.kind()).toBe("openai_compatible");
      expect(p7.authMode()).toBe("api_key");

      using p8 = systemOne("ts-key");
      expect(p8.kind()).toBe("system_one");
      expect(p8.authMode()).toBe("api_key");
      expect(p8.decider).toBeDefined();
      expect(p8.chat).toBeUndefined();

      using p8Local = systemOne(undefined, { base_url: "http://127.0.0.1:11434" });
      expect(p8Local.authMode()).toBe("unspecified");
    }

    // Fail-closed validation checks
    const expectConfigErr = (fn: () => unknown): void => {
      try {
        fn();
        expect.unreachable("expected LlmClientError.configuration");
      } catch (err) {
        expect(err).toBeInstanceOf(LlmClientError);
        expect((err as LlmClientError).kind).toBe("configuration");
      }
    };

    expectConfigErr(() => openai("sk-non-ascii-\u00e9"));
    expectConfigErr(() => openai("sk-ok", { base_url: "http://remote.example.com" }));
    expectConfigErr(() =>
      openai("sk-ok", { bogus: 123 } as unknown as ClientOptions & { base_url?: string }),
    );
    expectConfigErr(() => geminiVertex("demo-proj", "europe-west4", ""));
    expectConfigErr(() => geminiVertex("demo-proj", "europe-west4", "   "));
    expectConfigErr(() => openaiCompatible("http://remote.example.com", "sk-k"));
    expectConfigErr(() => openaiCompatible("https://remote.example.com"));
    expectConfigErr(() => openaiCompatible("http://127.0.0.1:11434", ""));
    expectConfigErr(() =>
      azureOpenai("https://example.openai.azure.com", "..", "2024-10-21", "az-key"),
    );
    expectConfigErr(() => systemOne());
    expectConfigErr(() => systemOne(undefined, { base_url: "https://decisions.example.com" }));
    expectConfigErr(() => systemOne("ts-key", { base_url: "http://decisions.example.com" }));

    // Closing a factory-constructed provider wipes secret bytes and fails closed on subsequent calls.
    const provider = openai("sk-wipe-canary-secret");
    provider.close();
    const req = createRequest({
      model: "gpt-6-luna",
      max_tokens: 32,
      messages: [userMessage("hi")],
    });
    for (const op of [
      () => provider.chat!.dispatch(req),
      () => provider.chat!.dispatchStream(req),
      () => provider.listModels(),
    ]) {
      try {
        await op();
        expect.unreachable("expected closed provider to reject");
      } catch (err) {
        expect(err).toBeInstanceOf(LlmClientError);
        expect((err as LlmClientError).kind).toBe("configuration");
        expect((err as LlmClientError).message).not.toContain("sk-wipe-canary-secret");
      }
    }

    // The wipe itself: closing a provider, or leaving its `using` block, zero-fills the provider's own
    // copy of the secret. Every zero-fill of a Uint8Array is recorded with the bytes it overwrote.
    const typedArrayProto = Object.getPrototypeOf(Uint8Array.prototype) as {
      fill: (this: Uint8Array, value: number, start?: number, end?: number) => Uint8Array;
    };
    const originalFill = typedArrayProto.fill;
    const wiped: string[] = [];
    const decoder = new TextDecoder();
    typedArrayProto.fill = function (this: Uint8Array, value, start, end) {
      if (value === 0) {
        wiped.push(decoder.decode(this));
      }
      return originalFill.call(this, value, start, end);
    };
    try {
      const factories: Array<[string, (secret: string) => Provider]> = [
        ["openai", (secret) => openai(secret)],
        ["gemini", (secret) => gemini(secret)],
        ["geminiVertex", (secret) => geminiVertex("demo-proj", "europe-west4", secret)],
        ["anthropic", (secret) => anthropic(secret)],
        ["openrouter", (secret) => openrouter(secret)],
        ["openaiCompatible", (secret) => openaiCompatible("https://compat.example.com", secret)],
        [
          "azureOpenai",
          (secret) =>
            azureOpenai("https://example.openai.azure.com", "gpt-6-luna", "2024-10-21", secret),
        ],
        ["systemOne", (secret) => systemOne(secret)],
      ];
      for (const [name, build] of factories) {
        const closeCanary = `sk-${name}-close-wipe-canary`;
        const provider = build(closeCanary);
        wiped.length = 0;
        provider.close();
        expect(wiped, `${name}: close() wipes the provider's copy`).toContain(closeCanary);

        const disposeCanary = `sk-${name}-dispose-wipe-canary`;
        {
          using _disposed = build(disposeCanary);
          wiped.length = 0;
        }
        expect(wiped, `${name}: [Symbol.dispose]() wipes the provider's copy`).toContain(
          disposeCanary,
        );
      }
    } finally {
      typedArrayProto.fill = originalFill;
    }
  });

  it("collectStream pushes before onChunk and closes iterator on aggregator, callback, and stream errors", async () => {
    function makeTrackedStream(
      steps: Array<() => StreamingChunk>,
    ): { stream: ChunkStream; isClosed: () => boolean } {
      let closed = false;
      let idx = 0;
      const stream: ChunkStream = {
        [Symbol.asyncIterator](): AsyncIterator<StreamingChunk> {
          return {
            async next(): Promise<IteratorResult<StreamingChunk>> {
              if (idx >= steps.length) {
                return { value: undefined, done: true };
              }
              const step = steps[idx++]!;
              return { value: step(), done: false };
            },
            async return(): Promise<IteratorResult<StreamingChunk>> {
              closed = true;
              return { value: undefined, done: true };
            },
          };
        },
      };
      return { stream, isClosed: () => closed };
    }

    // 1. Invalid chunk fails push() BEFORE onChunk runs, and iterator is closed.
    const s1 = makeTrackedStream([
      () => ({ kind: "text_delta", text: "ok" }),
      () => ({ kind: "tool_use_stop" }), // invalid: no matching start
    ]);
    const seen1: StreamingChunk[] = [];
    await expect(
      collectStream(s1.stream, (ch) => {
        seen1.push(ch);
      }),
    ).rejects.toSatisfy((err: unknown) => err instanceof LlmClientError && err.kind === "parse");
    expect(seen1).toEqual([{ kind: "text_delta", text: "ok" }]);
    expect(s1.isClosed()).toBe(true);

    // 2. Callback throwing still closes the iterator and propagates the callback error.
    const s2 = makeTrackedStream([
      () => ({ kind: "text_delta", text: "first" }),
      () => ({ kind: "text_delta", text: "second" }),
    ]);
    await expect(
      collectStream(s2.stream, () => {
        throw new Error("callback boom");
      }),
    ).rejects.toThrow("callback boom");
    expect(s2.isClosed()).toBe(true);

    // 3. Stream throwing still closes the iterator and propagates the stream error.
    const s3 = makeTrackedStream([
      () => ({ kind: "text_delta", text: "ok" }),
      () => {
        throw LlmClientError.upstreamTimeout("stream_idle");
      },
    ]);
    await expect(collectStream(s3.stream)).rejects.toSatisfy(
      (err: unknown) =>
        err instanceof LlmClientError &&
        err.error.kind === "upstream_timeout" &&
        err.error.phase === "stream_idle",
    );
    expect(s3.isClosed()).toBe(true);

    // 4. Normal completion returns aggregated LlmResponse and closes iterator.
    const s4 = makeTrackedStream([
      () => ({ kind: "model_id", model: "gpt-6-luna" }),
      () => ({ kind: "text_delta", text: "hi" }),
      () => ({
        kind: "message_delta",
        finish_reason: { kind: "end_turn" },
        usage: { input_tokens: 2, output_tokens: 1, cached_tokens: 0 },
      }),
    ]);
    const resp = await collectStream(s4.stream);
    expect(responseText(resp)).toBe("hi");
    expect(resp.model_id).toBe("gpt-6-luna");
    expect(s4.isClosed()).toBe(true);
  });

  it("collectStream surfaces a failed close after a clean stream, and keeps the stream's own error over it", async () => {
    function closeFails(steps: Array<() => StreamingChunk>): ChunkStream {
      let idx = 0;
      return {
        [Symbol.asyncIterator](): AsyncIterator<StreamingChunk> {
          return {
            async next(): Promise<IteratorResult<StreamingChunk>> {
              if (idx >= steps.length) {
                return { value: undefined, done: true };
              }
              return { value: steps[idx++]!(), done: false };
            },
            async return(): Promise<IteratorResult<StreamingChunk>> {
              throw new Error("close boom");
            },
          };
        },
      };
    }
    const clean = closeFails([
      () => ({ kind: "text_delta", text: "hi" }),
      () => ({ kind: "message_delta", finish_reason: { kind: "end_turn" } }),
    ]);
    await expect(collectStream(clean)).rejects.toThrow("close boom");

    const failing = closeFails([
      () => ({ kind: "text_delta", text: "hi" }),
      () => {
        throw new Error("stream boom");
      },
    ]);
    await expect(collectStream(failing)).rejects.toThrow("stream boom");
  });

  it("toolResult helpers accept tool_use blocks and toolResultsMessage rejects non-tool_result blocks at runtime", () => {
    const call: Extract<ContentBlock, { kind: "tool_use" }> = {
      kind: "tool_use",
      id: "call_42",
      name: "lookup",
      input: { q: "Oslo" },
      signature: "sig-42",
    };

    expect(toolResultBlock(call, '{"ok":true}')).toEqual({
      kind: "tool_result",
      tool_use_id: "call_42",
      output: '{"ok":true}',
      is_error: false,
    });
    expect(toolResultMessage(call, '{"ok":true}')).toEqual({
      role: "user",
      content: [
        { kind: "tool_result", tool_use_id: "call_42", output: '{"ok":true}', is_error: false },
      ],
    });
    expect(toolErrorMessage(call, "boom")).toEqual({
      role: "user",
      content: [{ kind: "tool_result", tool_use_id: "call_42", output: "boom", is_error: true }],
    });

    // Runtime non-tool_result element fails closed with configuration error.
    expect(() =>
      toolResultsMessage([
        { kind: "text", text: "not a tool_result" } as unknown as Extract<
          ContentBlock,
          { kind: "tool_result" }
        >,
      ]),
    ).toThrow(LlmClientError);
    try {
      toolResultsMessage([
        { kind: "text", text: "bad" } as unknown as Extract<ContentBlock, { kind: "tool_result" }>,
      ]);
    } catch (err) {
      expect(err instanceof LlmClientError && err.kind === "configuration").toBe(true);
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
        case "system_one":
          break;
        default:
          assertNever(k);
      }
    }
    for (const t of ALL_QUESTION_TYPES) {
      switch (t) {
        case "yes_no":
        case "choice":
        case "score":
          break;
        default:
          assertNever(t);
      }
    }
    const questions: Question[] = [
      { kind: "yes_no", id: "a", instructions: "x" },
      { kind: "choice", id: "b", instructions: "x", options: [{ name: "p" }, { name: "q" }] },
      { kind: "score", id: "c", instructions: "x", levels: ["low", "high"] },
    ];
    for (const q of questions) {
      const kind: QuestionType = q.kind;
      switch (q.kind) {
        case "yes_no":
        case "choice":
        case "score":
          expect(kind).toBe(q.kind);
          break;
        default:
          assertNever(q);
      }
    }
    const parts: StatePart[] = [
      { kind: "text", text: "x" },
      { kind: "json", value: {} },
      { kind: "image", source: { kind: "url", url: "https://example.com/a.png" } },
    ];
    for (const p of parts) {
      switch (p.kind) {
        case "text":
        case "json":
        case "image":
          break;
        default:
          assertNever(p);
      }
    }
    const states: DecisionState[] = [
      { kind: "text", text: "x" },
      { kind: "json", value: {} },
      { kind: "parts", parts },
    ];
    for (const s of states) {
      switch (s.kind) {
        case "text":
        case "json":
        case "parts":
          break;
        default:
          assertNever(s);
      }
    }
    const answers: Answer[] = [
      { kind: "yes_no", id: "a" },
      { kind: "choice", id: "b" },
      { kind: "score", id: "c" },
      { kind: "refused", id: "d" },
    ];
    for (const a of answers) {
      switch (a.kind) {
        case "yes_no":
        case "choice":
        case "score":
        case "refused":
          break;
        default:
          assertNever(a);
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
    for (const f of ALL_REASONING_FIELDS) {
      switch (f) {
        case "reasoning_content":
        case "reasoning":
        case "content":
          break;
        default:
          assertNever(f);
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
    for (const key of ALL_AIMD_KEYS) {
      switch (key) {
        case "provider_model":
        case "provider":
          break;
        default:
          assertNever(key);
      }
    }
    for (const background of ALL_IMAGE_BACKGROUNDS) {
      switch (background) {
        case "opaque":
        case "transparent":
          break;
        default:
          assertNever(background);
      }
    }
    for (const format of ALL_IMAGE_FORMATS) {
      switch (format) {
        case "png":
        case "jpeg":
        case "webp":
          break;
        default:
          assertNever(format);
      }
    }
    for (const format of ALL_SPEECH_FORMATS) {
      switch (format) {
        case "wav":
        case "pcm":
        case "mp3":
        case "opus":
        case "aac":
        case "flac":
          break;
        default:
          assertNever(format);
      }
    }
    for (const e of ALL_REASONING_EFFORTS) {
      switch (e) {
        case "none":
        case "minimal":
        case "low":
        case "medium":
        case "high":
        case "xhigh":
        case "max":
          break;
        default:
          assertNever(e);
      }
    }
    for (const cap of ALL_CHAT_CAPABILITIES) {
      switch (cap) {
        case "streaming":
        case "tool_use":
        case "structured_outputs":
        case "prompt_caching":
        case "web_search":
        case "web_fetch":
        case "code_execution":
        case "file_search":
        case "mcp":
        case "tool_search":
        case "computer_use":
        case "multiple_opening_system_messages":
        case "later_system_message":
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
      { kind: "paused" },
      { kind: "malformed_output" },
      { kind: "filtered", reason: { kind: "safety" } },
    ];
    for (const fr of frList) {
      switch (fr.kind) {
        case "end_turn":
        case "max_tokens":
        case "stop_sequence":
        case "tool_use":
        case "paused":
        case "malformed_output":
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
        case "image":
        case "document":
        case "tool_use":
        case "tool_result":
        case "thinking":
        case "redacted_thinking":
        case "provider_tool":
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
        capabilities: ["streaming"],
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
    });
    expect(() => createProvider(gemProfile, validAdc)).toThrow(/closed/);

    // 3. An SSE line of exactly the cap ending with CRLF succeeds; one byte more fails.
    const encoder = new TextEncoder();
    const parser1 = new SseParser();
    const exactLine = new Uint8Array(MAX_SSE_LINE_BYTES + 4);
    exactLine.set(encoder.encode("data: "), 0);
    exactLine.fill(0x61, 6, MAX_SSE_LINE_BYTES);
    exactLine.set(encoder.encode("\r\n\r\n"), MAX_SSE_LINE_BYTES);
    const events = parser1.pushBytes(exactLine);
    expect(events).toHaveLength(1);
    expect(events[0]!.data).toHaveLength(MAX_SSE_LINE_BYTES - 6);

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
    });
    const dupCatalog: ModelSpec[] = [
      parseModelSpec({
        id: "m-one",
        aliases: ["shared"],
        provider: "openai",
        display_name: "One",
        context_window: 128000,
        max_output: 4096,
        capabilities: ["streaming"],
      }),
      parseModelSpec({
        id: "m-two",
        aliases: ["shared"],
        provider: "openai",
        display_name: "Two",
        context_window: 128000,
        max_output: 4096,
        capabilities: ["streaming"],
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
