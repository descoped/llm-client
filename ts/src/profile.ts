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
  | "openrouter";

export const ALL_PROVIDER_KINDS: readonly ProviderKind[] = [
  "openai",
  "openai_compatible",
  "gemini",
  "anthropic",
  "openrouter",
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
const WHITE_SPACE_EDGES = /^\p{White_Space}+|\p{White_Space}+$/gu;
const NON_ASCII = /[^\x00-\x7f]/;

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
    const code = raw.charCodeAt(i);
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

  // The authority is judged as written, so it must be what the URL parser connects to: ASCII only
  // (an IDNA mapping would turn it into another host), and no `\` (read as a path delimiter) or
  // `%` (decoded into the host).
  const afterScheme = raw.slice(schemeEnd + 3);
  const authorityEnd = afterScheme.search(/[/?#]/);
  const authority = authorityEnd === -1 ? afterScheme : afterScheme.slice(0, authorityEnd);
  if (NON_ASCII.test(authority)) {
    throw new ProfileValidationError({
      kind: "invalid_base_url",
      detail: "base_url host must be ASCII; write an internationalized host in its IDNA form (xn--)",
    });
  }
  if (authority.includes("\\") || authority.includes("%")) {
    throw new ProfileValidationError({
      kind: "invalid_base_url",
      detail: "base_url authority must not contain '\\' or '%'",
    });
  }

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

  if (parsed.username !== "" || parsed.password !== "") {
    throw new ProfileValidationError({
      kind: "invalid_base_url",
      detail: "base_url must not contain userinfo",
    });
  }
  // The authority as written, so a bare `@` (`https://@example.com`) is userinfo too.
  if (authority.includes("@")) {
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

  const loopback = isLoopbackAuthority(authority);
  if (parsed.protocol === "https:") {
    // Allowed
  } else if (parsed.protocol === "http:") {
    if (!loopback) {
      throw new ProfileValidationError({
        kind: "insecure_base_url",
        url: raw,
      });
    }
  } else {
    const scheme = parsed.protocol.replace(/:$/, "");
    throw new ProfileValidationError({
      kind: "invalid_base_url",
      detail: `unsupported scheme '${scheme}'`,
    });
  }

  const normalized = raw.replace(/\/+$/, "");
  return { normalized, loopback };
}

function optString(value: unknown, field: string): string | undefined {
  if (value === undefined || value === null) {
    return undefined;
  }
  if (typeof value === "string") {
    return value;
  }
  throw new ProfileValidationError({
    kind: "invalid_id",
    detail: `field '${field}' must be a string`,
  });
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
  /** Whether a provider may be built without a credential: loopback `openai_compatible` only. */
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
    for (const key of Object.keys(params)) {
      if (!KNOWN_PROFILE_FIELDS.has(key)) {
        throw new ProfileValidationError({ kind: "unknown_field", field: key });
      }
    }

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

    const rawApiVersion =
      params.api_version !== undefined && params.api_version !== null
        ? params.api_version
        : undefined;
    const rawDeployment =
      params.deployment !== undefined && params.deployment !== null ? params.deployment : undefined;
    const reasoningField =
      params.reasoning_field !== undefined && params.reasoning_field !== null
        ? params.reasoning_field
        : undefined;

    if (reasoningField !== undefined && !isReasoningField(reasoningField)) {
      throw new ProfileValidationError({
        kind: "invalid_id",
        detail: "invalid reasoning_field",
      });
    }

    // Fields allowed ONLY on openai_compatible
    if (params.kind !== "openai_compatible") {
      if (rawApiVersion !== undefined) {
        throw new ProfileValidationError({
          kind: "field_not_honoured",
          field: "api_version",
          provider_kind: params.kind,
        });
      }
      if (rawDeployment !== undefined) {
        throw new ProfileValidationError({
          kind: "field_not_honoured",
          field: "deployment",
          provider_kind: params.kind,
        });
      }
      if (reasoningField !== undefined) {
        throw new ProfileValidationError({
          kind: "field_not_honoured",
          field: "reasoning_field",
          provider_kind: params.kind,
        });
      }
    }

    let apiVersion: string | undefined;
    let deployment: string | undefined;
    if (rawApiVersion !== undefined && rawDeployment !== undefined) {
      if (WHITE_SPACE_ONLY.test(rawApiVersion) || WHITE_SPACE_ONLY.test(rawDeployment)) {
        throw new ProfileValidationError({
          kind: "invalid_azure_config",
          detail: "api_version and deployment must be non-empty",
        });
      }
      const deploymentCore = rawDeployment.replace(WHITE_SPACE_EDGES, "");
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
      apiVersion = rawApiVersion;
      deployment = rawDeployment;
    } else if (rawApiVersion !== undefined || rawDeployment !== undefined) {
      throw new ProfileValidationError({
        kind: "invalid_azure_config",
        detail: "api_version and deployment must both be set or both omitted",
      });
    }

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

    const allowsAuthless =
      params.kind === "openai_compatible" && isLoopback && apiVersion === undefined;

    // Duplicates are dropped, keeping the first occurrence (spec: `serves` is normalized).
    const serves =
      params.serves !== undefined && params.serves !== null ? [...new Set(params.serves)] : [];
    const defaultModel =
      params.default_model !== undefined && params.default_model !== null
        ? params.default_model
        : undefined;
    const defaultReasoning =
      params.default_reasoning !== undefined && params.default_reasoning !== null
        ? params.default_reasoning
        : undefined;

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
    for (const key of Object.keys(value)) {
      if (!KNOWN_PROFILE_FIELDS.has(key)) {
        throw new ProfileValidationError({ kind: "unknown_field", field: key });
      }
    }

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
    let reasoning_field: ReasoningField | undefined;
    const rawReasoningField = value["reasoning_field"];
    if (rawReasoningField !== undefined && rawReasoningField !== null) {
      if (!isReasoningField(rawReasoningField)) {
        throw new ProfileValidationError({
          kind: "invalid_id",
          detail: "invalid reasoning_field",
        });
      }
      reasoning_field = rawReasoningField;
    }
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

    let default_reasoning: ReasoningEffort | undefined;
    const rawReasoning = value["default_reasoning"];
    if (rawReasoning !== undefined && rawReasoning !== null) {
      if (!isReasoningEffort(rawReasoning)) {
        throw new ProfileValidationError({
          kind: "invalid_id",
          detail: "invalid default_reasoning",
        });
      }
      default_reasoning = rawReasoning;
    }

    return ProviderProfile.create({
      id,
      kind: kindVal,
      ...(base_url !== undefined ? { base_url } : {}),
      ...(api_version !== undefined ? { api_version } : {}),
      ...(deployment !== undefined ? { deployment } : {}),
      ...(reasoning_field !== undefined ? { reasoning_field } : {}),
      serves,
      ...(default_model !== undefined ? { default_model } : {}),
      ...(default_reasoning !== undefined ? { default_reasoning } : {}),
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
