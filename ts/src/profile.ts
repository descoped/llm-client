import { CredentialRef, isValidIdentifier } from "./credential.js";
import { ProfileValidationError } from "./error.js";
import { assertNever } from "./exhaustive.js";
import { isPlainObject, isReasoningEffort, type ReasoningEffort } from "./types.js";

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

export interface ProviderProfileParams {
  readonly id: string;
  readonly kind: ProviderKind;
  readonly credential_ref?: string | null;
  readonly base_url?: string | null;
  readonly api_version?: string | null;
  readonly deployment?: string | null;
  readonly serves?: readonly string[] | null;
  readonly default_model?: string | null;
  readonly default_reasoning?: ReasoningEffort | null;
}

export interface NormalizedProviderProfileJson {
  readonly id: string;
  readonly kind: ProviderKind;
  readonly credential_ref: string | null;
  readonly base_url: string | null;
  readonly api_version: string | null;
  readonly deployment: string | null;
  readonly serves: readonly string[];
  readonly default_model: string | null;
  readonly default_reasoning: ReasoningEffort | null;
}

const KNOWN_PROFILE_FIELDS: ReadonlySet<string> = new Set([
  "id",
  "kind",
  "credential_ref",
  "base_url",
  "api_version",
  "deployment",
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

function validateAndNormalizeBaseUrl(raw: string): { normalized: string; loopback: boolean } {
  if (raw.length === 0 || raw !== raw.trim()) {
    throw new ProfileValidationError({
      kind: "invalid_base_url",
      detail: "base_url must not be empty or have leading/trailing whitespace",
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

  if (!raw.includes("://")) {
    throw new ProfileValidationError({
      kind: "invalid_base_url",
      detail: "base_url must be an absolute URL with scheme://authority",
    });
  }

  let parsed: URL;
  try {
    parsed = new URL(raw);
  } catch (err) {
    throw new ProfileValidationError({
      kind: "invalid_base_url",
      detail: `malformed URL '${raw}': ${err instanceof Error ? err.message : String(err)}`,
    });
  }

  if (parsed.username !== "" || parsed.password !== "") {
    throw new ProfileValidationError({
      kind: "invalid_base_url",
      detail: "base_url must not contain userinfo",
    });
  }
  // The authority as written, so a bare `@` (`https://@example.com`) is userinfo too.
  const afterScheme = raw.slice(raw.indexOf("://") + 3);
  const authorityEnd = afterScheme.search(/[/?#]/);
  const authority = authorityEnd === -1 ? afterScheme : afterScheme.slice(0, authorityEnd);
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

  if (!parsed.hostname) {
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
  readonly credentialRef: CredentialRef | undefined;
  readonly baseUrl: string | undefined;
  readonly apiVersion: string | undefined;
  readonly deployment: string | undefined;
  readonly serves: readonly string[];
  readonly defaultModel: string | undefined;
  readonly defaultReasoning: ReasoningEffort | undefined;

  private constructor(fields: {
    id: string;
    kind: ProviderKind;
    credentialRef: CredentialRef | undefined;
    baseUrl: string | undefined;
    apiVersion: string | undefined;
    deployment: string | undefined;
    serves: readonly string[];
    defaultModel: string | undefined;
    defaultReasoning: ReasoningEffort | undefined;
  }) {
    this.id = fields.id;
    this.kind = fields.kind;
    this.credentialRef = fields.credentialRef;
    this.baseUrl = fields.baseUrl;
    this.apiVersion = fields.apiVersion;
    this.deployment = fields.deployment;
    this.serves = Object.freeze([...fields.serves]);
    this.defaultModel = fields.defaultModel;
    this.defaultReasoning = fields.defaultReasoning;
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
        detail: `id '${String(params.id)}' must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$`,
      });
    }

    if (!isProviderKind(params.kind)) {
      throw new ProfileValidationError({
        kind: "invalid_id",
        detail: `invalid kind: ${String(params.kind)}`,
      });
    }

    let credentialRef: CredentialRef | undefined;
    if (params.credential_ref !== undefined && params.credential_ref !== null) {
      if (typeof params.credential_ref !== "string") {
        throw new ProfileValidationError({
          kind: "invalid_credential_ref",
          detail: "credential_ref must be a string",
        });
      }
      try {
        credentialRef = CredentialRef.create(params.credential_ref);
      } catch (err) {
        throw new ProfileValidationError({
          kind: "invalid_credential_ref",
          detail: err instanceof Error ? err.message : String(err),
        });
      }
    }

    const rawApiVersion =
      params.api_version !== undefined && params.api_version !== null
        ? params.api_version
        : undefined;
    const rawDeployment =
      params.deployment !== undefined && params.deployment !== null ? params.deployment : undefined;

    // Azure fields allowed ONLY on openai_compatible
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
    }

    let apiVersion: string | undefined;
    let deployment: string | undefined;
    if (rawApiVersion !== undefined && rawDeployment !== undefined) {
      if (rawApiVersion.trim().length === 0 || rawDeployment.trim().length === 0) {
        throw new ProfileValidationError({
          kind: "invalid_azure_config",
          detail: "api_version and deployment must be non-empty",
        });
      }
      if (rawDeployment.trim() === "." || rawDeployment.trim() === "..") {
        throw new ProfileValidationError({
          kind: "invalid_azure_config",
          detail: "deployment must not be '.' or '..'",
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
    if (credentialRef === undefined && !allowsAuthless) {
      throw new ProfileValidationError({
        kind: "missing_credential_ref",
        profile_id: params.id,
      });
    }

    const serves = params.serves !== undefined && params.serves !== null ? [...params.serves] : [];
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
        detail: `invalid default_reasoning: ${String(defaultReasoning)}`,
      });
    }

    return new ProviderProfile({
      id: params.id,
      kind: params.kind,
      credentialRef,
      baseUrl,
      apiVersion,
      deployment,
      serves,
      defaultModel,
      defaultReasoning,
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
        detail: `invalid kind: ${String(kindVal)}`,
      });
    }

    const credential_ref = optString(value["credential_ref"], "credential_ref");
    const base_url = optString(value["base_url"], "base_url");
    const api_version = optString(value["api_version"], "api_version");
    const deployment = optString(value["deployment"], "deployment");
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
          detail: `invalid default_reasoning: ${String(rawReasoning)}`,
        });
      }
      default_reasoning = rawReasoning;
    }

    return ProviderProfile.create({
      id,
      kind: kindVal,
      ...(credential_ref !== undefined ? { credential_ref } : {}),
      ...(base_url !== undefined ? { base_url } : {}),
      ...(api_version !== undefined ? { api_version } : {}),
      ...(deployment !== undefined ? { deployment } : {}),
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
      credential_ref: this.credentialRef !== undefined ? this.credentialRef.value : null,
      base_url: this.baseUrl ?? null,
      api_version: this.apiVersion ?? null,
      deployment: this.deployment ?? null,
      serves: [...this.serves],
      default_model: this.defaultModel ?? null,
      default_reasoning: this.defaultReasoning ?? null,
    };
  }
}
