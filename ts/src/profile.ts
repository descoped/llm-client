import { ProfileValidationError } from "./error.js";
import { assertNever } from "./exhaustive.js";
import { isPlainObject, isReasoningEffort, type ReasoningEffort } from "./types.js";

const IDENTIFIER_RE = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/;

function isValidIdentifier(value: string): boolean {
  return IDENTIFIER_RE.test(value);
}

export type ProviderKind =
  | "openai"
  | "openai_compatible"
  | "gemini"
  | "anthropic"
  | "openrouter"
  /** TypeSafe's System One decision protocol (`spec/v0.1.md` §7.6): decisions and no chat. */
  | "system_one";

export const ALL_PROVIDER_KINDS: readonly ProviderKind[] = [
  "openai",
  "openai_compatible",
  "gemini",
  "anthropic",
  "openrouter",
  "system_one",
] as const;

const PROVIDER_KIND_SET: ReadonlySet<string> = new Set(ALL_PROVIDER_KINDS);

export function isProviderKind(value: unknown): value is ProviderKind {
  return typeof value === "string" && PROVIDER_KIND_SET.has(value);
}

export function catalogProviderForKind(kind: ProviderKind): string {
  switch (kind) {
    case "openai":
    case "openai_compatible":
      return "openai";
    case "gemini":
      return "gemini";
    case "anthropic":
      return "anthropic";
    case "openrouter":
      return "openrouter";
    case "system_one":
      return "system_one";
    default:
      return assertNever(kind, "unhandled ProviderKind");
  }
}

/**
 * The assistant message field in which an `openai_compatible` server takes its reasoning text back.
 * Servers differ, and some refuse a field they do not know.
 */
export type ReasoningField = "reasoning_content" | "reasoning";

export const ALL_REASONING_FIELDS: readonly ReasoningField[] = [
  "reasoning_content",
  "reasoning",
] as const;

const REASONING_FIELD_SET: ReadonlySet<string> = new Set(ALL_REASONING_FIELDS);

export function isReasoningField(value: unknown): value is ReasoningField {
  return typeof value === "string" && REASONING_FIELD_SET.has(value);
}

export interface ProviderProfileParams {
  readonly id: string;
  readonly kind: ProviderKind;
  readonly base_url?: string | null;
  readonly api_version?: string | null;
  readonly deployment?: string | null;
  readonly reasoning_field?: ReasoningField | null;
  readonly serves?: readonly string[] | null;
  readonly default_model?: string | null;
  readonly default_reasoning?: ReasoningEffort | null;
}

export interface NormalizedProviderProfileJson {
  readonly id: string;
  readonly kind: ProviderKind;
  readonly base_url: string | null;
  readonly api_version: string | null;
  readonly deployment: string | null;
  readonly reasoning_field: ReasoningField | null;
  readonly serves: readonly string[];
  readonly default_model: string | null;
  readonly default_reasoning: ReasoningEffort | null;
}

const KNOWN_PROFILE_FIELDS: ReadonlySet<string> = new Set([
  "id",
  "kind",
  "base_url",
  "api_version",
  "deployment",
  "reasoning_field",
  "serves",
  "default_model",
  "default_reasoning",
]);

/**
 * Exact loopback hosts only (spec §2.1), judged on the host as written: `localhost`
 * (case-insensitive), `127.0.0.1` and `[::1]`. The URL parser's normal forms (`127.1`,
 * `2130706433`, `0x7f.0.0.1`, `[0:0:0:0:0:0:0:1]`) are refused.
 */
function isLoopbackAuthority(authority: string): boolean {
  const host = authority.startsWith("[")
    ? authority.slice(0, authority.indexOf("]") + 1)
    : (authority.split(":")[0] ?? "");
  return host.toLowerCase() === "localhost" || host === "127.0.0.1" || host === "[::1]";
}

// Blank and surrounding whitespace are the Unicode White_Space property (spec §2.5), not
// `String.prototype.trim`'s set (which strips U+FEFF and keeps U+0085).
const WHITE_SPACE = /\p{White_Space}/u;
const WHITE_SPACE_ONLY = /^\p{White_Space}*$/u;
const NON_ASCII = /[^\x00-\x7f]/;

/**
 * `text` without the White_Space at either end, found one character at a time from each end, so the
 * time is linear in the length (a regex alternative backtracks over every inner run of whitespace).
 */
function trimWhiteSpace(text: string): string {
  let start = 0;
  let end = text.length;
  while (start < end && WHITE_SPACE.test(text[start]!)) {
    start += 1;
  }
  while (end > start && WHITE_SPACE.test(text[end - 1]!)) {
    end -= 1;
  }
  return text.slice(start, end);
}

/** `url` without the `/` characters it ends with, found from the end in linear time. */
function withoutTrailingSlashes(url: string): string {
  let end = url.length;
  while (end > 0 && url[end - 1] === "/") {
    end -= 1;
  }
  return url.slice(0, end);
}

/**
 * The authority is judged as written, so it must be what the URL parser connects to: ASCII only
 * (an IDNA mapping would turn it into another host), and no `\` (read as a path delimiter) or
 * `%` (decoded into the host).
 */
function checkAuthorityAsWritten(authority: string): void {
  if (NON_ASCII.test(authority)) {
    throw new ProfileValidationError({
      kind: "invalid_base_url",
      detail: "base_url host must be ASCII; write an internationalized host in its IDNA form (xn--)",
    });
  }
  if (authority.includes("\\") || authority.includes("%")) {
    throw new ProfileValidationError({
      kind: "invalid_base_url",
      detail: String.raw`base_url authority must not contain '\' or '%'`,
    });
  }
}

function validateAndNormalizeBaseUrl(raw: string): { normalized: string; loopback: boolean } {
  if (raw.length === 0) {
    throw new ProfileValidationError({
      kind: "invalid_base_url",
      detail: "base_url must not be empty",
    });
  }
  // Whitespace is the Unicode White_Space property (spec §2.5).
  if (WHITE_SPACE.test(raw)) {
    throw new ProfileValidationError({
      kind: "invalid_base_url",
      detail: "base_url must not contain whitespace",
    });
  }
  for (let i = 0; i < raw.length; i++) {
    const code = raw.codePointAt(i)!;
    if (code < 0x20 || code === 0x7f) {
      throw new ProfileValidationError({
        kind: "invalid_base_url",
        detail: "base_url must not contain control characters",
      });
    }
  }

  // The scheme must be followed directly by `//`: the authority judged below is then the one
  // the URL parser connects to (`http:evil.example/://localhost` is refused).
  const schemeEnd = raw.indexOf("://");
  if (schemeEnd === -1 || !/^[A-Za-z][A-Za-z0-9+.-]*$/.test(raw.slice(0, schemeEnd))) {
    throw new ProfileValidationError({
      kind: "invalid_base_url",
      detail: "base_url must be an absolute URL with scheme://authority",
    });
  }

  const afterScheme = raw.slice(schemeEnd + 3);
  const authorityEnd = afterScheme.search(/[/?#]/);
  const authority = authorityEnd === -1 ? afterScheme : afterScheme.slice(0, authorityEnd);
  checkAuthorityAsWritten(authority);

  let parsed: URL;
  try {
    parsed = new URL(raw);
  } catch {
    // The message never echoes `raw`: it may carry `user:password@` userinfo.
    throw new ProfileValidationError({
      kind: "invalid_base_url",
      detail: "malformed URL",
    });
  }

  // The authority as written too, so a bare `@` (`https://@example.com`) is userinfo.
  if (parsed.username !== "" || parsed.password !== "" || authority.includes("@")) {
    throw new ProfileValidationError({
      kind: "invalid_base_url",
      detail: "base_url must not contain userinfo",
    });
  }

  if (parsed.search !== "" || parsed.hash !== "" || raw.includes("?") || raw.includes("#")) {
    throw new ProfileValidationError({
      kind: "invalid_base_url",
      detail: "base_url must not contain query or fragment",
    });
  }

  if (!parsed.hostname || authority === "") {
    throw new ProfileValidationError({
      kind: "invalid_base_url",
      detail: "base_url must have a host",
    });
  }

  if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
    const scheme = parsed.protocol.replace(/:$/, "");
    throw new ProfileValidationError({
      kind: "invalid_base_url",
      detail: `unsupported scheme '${scheme}'`,
    });
  }
  // Plain http reaches loopback only.
  const loopback = isLoopbackAuthority(authority);
  if (parsed.protocol === "http:" && !loopback) {
    throw new ProfileValidationError({
      kind: "insecure_base_url",
      url: raw,
    });
  }

  return { normalized: withoutTrailingSlashes(raw), loopback };
}

/** An optional string field of a profile's JSON: `null` when absent. */
function optString(value: unknown, field: string): string | null {
  if (value === undefined || value === null) {
    return null;
  }
  if (typeof value === "string") {
    return value;
  }
  throw new ProfileValidationError({
    kind: "invalid_id",
    detail: `field '${field}' must be a string`,
  });
}

/** An optional field of a profile's JSON that names one value of a closed set: `null` when absent. */
function optMember<T>(value: unknown, isMember: (v: unknown) => v is T, field: string): T | null {
  if (value === undefined || value === null) {
    return null;
  }
  if (isMember(value)) {
    return value;
  }
  throw new ProfileValidationError({
    kind: "invalid_id",
    detail: `invalid ${field}`,
  });
}

/** Refuses a key a profile does not have, also on an object cast from untrusted JSON. */
function rejectUnknownFields(fields: object): void {
  for (const key of Object.keys(fields)) {
    if (!KNOWN_PROFILE_FIELDS.has(key)) {
      throw new ProfileValidationError({ kind: "unknown_field", field: key });
    }
  }
}

/** A local server often runs without a key (spec §2.2). */
function allowsAuthlessOn(
  kind: ProviderKind,
  isLoopback: boolean,
  apiVersion: string | undefined,
): boolean {
  switch (kind) {
    case "openai_compatible":
      return isLoopback && apiVersion === undefined;
    case "system_one":
      return isLoopback;
    case "openai":
    case "gemini":
    case "anthropic":
    case "openrouter":
      return false;
    default:
      return assertNever(kind, "unhandled ProviderKind");
  }
}

/** Refuses a field that only `openai_compatible` honours, set on another kind (spec §2.3). */
function checkCompatibleOnlyFields(
  kind: ProviderKind,
  fields: ReadonlyArray<readonly [string, string | undefined]>,
): void {
  if (kind === "openai_compatible") {
    return;
  }
  for (const [field, value] of fields) {
    if (value !== undefined) {
      throw new ProfileValidationError({ kind: "field_not_honoured", field, provider_kind: kind });
    }
  }
}

/**
 * The Azure fields (spec §2.3): `api_version` and `deployment` both set, neither blank, a deployment
 * that is no dot segment and no `reasoning_field` beside them; or both left out.
 */
function validateAzureFields(
  apiVersion: string | undefined,
  deployment: string | undefined,
  reasoningField: ReasoningField | undefined,
): void {
  if (apiVersion === undefined && deployment === undefined) {
    return;
  }
  if (apiVersion === undefined || deployment === undefined) {
    throw new ProfileValidationError({
      kind: "invalid_azure_config",
      detail: "api_version and deployment must both be set or both omitted",
    });
  }
  if (WHITE_SPACE_ONLY.test(apiVersion) || WHITE_SPACE_ONLY.test(deployment)) {
    throw new ProfileValidationError({
      kind: "invalid_azure_config",
      detail: "api_version and deployment must be non-empty",
    });
  }
  const deploymentCore = trimWhiteSpace(deployment);
  if (deploymentCore === "." || deploymentCore === "..") {
    throw new ProfileValidationError({
      kind: "invalid_azure_config",
      detail: "deployment must not be '.' or '..'",
    });
  }
  if (reasoningField !== undefined) {
    throw new ProfileValidationError({
      kind: "invalid_azure_config",
      detail: "reasoning_field cannot be set with the Azure fields",
    });
  }
}

/** Validated, immutable, secret-free provider profile. */
export class ProviderProfile {
  readonly id: string;
  readonly kind: ProviderKind;
  readonly baseUrl: string | undefined;
  readonly apiVersion: string | undefined;
  readonly deployment: string | undefined;
  /** The assistant message field in which the server takes its reasoning text back. */
  readonly reasoningField: ReasoningField | undefined;
  readonly serves: readonly string[];
  readonly defaultModel: string | undefined;
  readonly defaultReasoning: ReasoningEffort | undefined;
  /**
   * Whether a provider may be built without a credential (spec §2.2): a loopback `system_one`, or a loopback
   * `openai_compatible` without the Azure fields.
   */
  readonly allowsAuthless: boolean;

  private constructor(fields: {
    id: string;
    kind: ProviderKind;
    baseUrl: string | undefined;
    apiVersion: string | undefined;
    deployment: string | undefined;
    reasoningField: ReasoningField | undefined;
    serves: readonly string[];
    defaultModel: string | undefined;
    defaultReasoning: ReasoningEffort | undefined;
    allowsAuthless: boolean;
  }) {
    this.id = fields.id;
    this.kind = fields.kind;
    this.baseUrl = fields.baseUrl;
    this.apiVersion = fields.apiVersion;
    this.deployment = fields.deployment;
    this.reasoningField = fields.reasoningField;
    this.serves = Object.freeze([...fields.serves]);
    this.defaultModel = fields.defaultModel;
    this.defaultReasoning = fields.defaultReasoning;
    this.allowsAuthless = fields.allowsAuthless;
    Object.freeze(this);
  }

  static create(params: ProviderProfileParams): ProviderProfile {
    // Reject unknown runtime keys even if caller passed an object literal cast from untrusted JSON.
    rejectUnknownFields(params);

    if (typeof params.id !== "string" || !isValidIdentifier(params.id)) {
      throw new ProfileValidationError({
        kind: "invalid_id",
        detail: "id must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$",
      });
    }

    if (!isProviderKind(params.kind)) {
      throw new ProfileValidationError({
        kind: "invalid_id",
        detail: "invalid kind",
      });
    }

    const apiVersion = params.api_version ?? undefined;
    const deployment = params.deployment ?? undefined;
    const reasoningField = params.reasoning_field ?? undefined;

    if (reasoningField !== undefined && !isReasoningField(reasoningField)) {
      throw new ProfileValidationError({
        kind: "invalid_id",
        detail: "invalid reasoning_field",
      });
    }

    checkCompatibleOnlyFields(params.kind, [
      ["api_version", apiVersion],
      ["deployment", deployment],
      ["reasoning_field", reasoningField],
    ]);

    validateAzureFields(apiVersion, deployment, reasoningField);

    let baseUrl: string | undefined;
    let isLoopback = false;
    if (params.base_url !== undefined && params.base_url !== null) {
      const validated = validateAndNormalizeBaseUrl(params.base_url);
      baseUrl = validated.normalized;
      isLoopback = validated.loopback;
    } else if (params.kind === "openai_compatible") {
      throw new ProfileValidationError({
        kind: "missing_base_url",
        profile_id: params.id,
      });
    }

    const allowsAuthless = allowsAuthlessOn(params.kind, isLoopback, apiVersion);

    // Duplicates are dropped, keeping the first occurrence (spec: `serves` is normalized).
    const serves =
      params.serves !== undefined && params.serves !== null ? [...new Set(params.serves)] : [];
    const defaultModel = params.default_model ?? undefined;
    const defaultReasoning = params.default_reasoning ?? undefined;

    if (defaultReasoning !== undefined && !isReasoningEffort(defaultReasoning)) {
      throw new ProfileValidationError({
        kind: "invalid_id",
        detail: "invalid default_reasoning",
      });
    }

    return new ProviderProfile({
      id: params.id,
      kind: params.kind,
      baseUrl,
      apiVersion,
      deployment,
      reasoningField,
      serves,
      defaultModel,
      defaultReasoning,
      allowsAuthless,
    });
  }

  /** Strict parser from a plain JSON object/map, refusing unknown keys fail-closed. */
  static fromJson(value: unknown): ProviderProfile {
    if (!isPlainObject(value)) {
      throw new ProfileValidationError({
        kind: "invalid_id",
        detail: "profile must be a JSON object",
      });
    }
    rejectUnknownFields(value);

    const id = value["id"];
    if (typeof id !== "string") {
      throw new ProfileValidationError({
        kind: "invalid_id",
        detail: "missing string field 'id'",
      });
    }

    const kindVal = value["kind"];
    if (!isProviderKind(kindVal)) {
      throw new ProfileValidationError({
        kind: "invalid_id",
        detail: "invalid kind",
      });
    }

    const base_url = optString(value["base_url"], "base_url");
    const api_version = optString(value["api_version"], "api_version");
    const deployment = optString(value["deployment"], "deployment");
    const reasoning_field = optMember(value["reasoning_field"], isReasoningField, "reasoning_field");
    const default_model = optString(value["default_model"], "default_model");

    let serves: string[] = [];
    const rawServes = value["serves"];
    if (rawServes !== undefined && rawServes !== null) {
      if (!Array.isArray(rawServes)) {
        throw new ProfileValidationError({
          kind: "invalid_id",
          detail: "serves must be an array of strings",
        });
      }
      serves = [];
      for (const item of rawServes) {
        if (typeof item !== "string") {
          throw new ProfileValidationError({
            kind: "invalid_id",
            detail: "serves entries must be strings",
          });
        }
        serves.push(item);
      }
    }

    const default_reasoning = optMember(
      value["default_reasoning"],
      isReasoningEffort,
      "default_reasoning",
    );

    // An absent field is null, as `create` takes it.
    return ProviderProfile.create({
      id,
      kind: kindVal,
      base_url,
      api_version,
      deployment,
      reasoning_field,
      serves,
      default_model,
      default_reasoning,
    });
  }

  isAzure(): boolean {
    return this.apiVersion !== undefined && this.deployment !== undefined;
  }

  toJSON(): NormalizedProviderProfileJson {
    return {
      id: this.id,
      kind: this.kind,
      base_url: this.baseUrl ?? null,
      api_version: this.apiVersion ?? null,
      deployment: this.deployment ?? null,
      reasoning_field: this.reasoningField ?? null,
      serves: [...this.serves],
      default_model: this.defaultModel ?? null,
      default_reasoning: this.defaultReasoning ?? null,
    };
  }
}
