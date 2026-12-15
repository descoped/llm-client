import { inspect } from "node:util";
import { LlmClientError, ProfileValidationError } from "./error.js";
import { assertNever } from "./exhaustive.js";

/** Secret-free projection of outbound credential kind, safe for health/status output and logs. */
export type ProviderAuthMode = "unspecified" | "api_key" | "oauth_bearer" | "gcp_adc";

export const ALL_PROVIDER_AUTH_MODES: readonly ProviderAuthMode[] = [
  "unspecified",
  "api_key",
  "oauth_bearer",
  "gcp_adc",
] as const;

export type ProviderCredentialKind = "api_key" | "oauth_bearer" | "gcp_adc";

const IDENTIFIER_RE = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/;
const GCP_LABEL_RE = /^[a-z0-9][a-z0-9-]{0,62}$/;

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder("utf-8", { fatal: true });

export function isValidIdentifier(value: string): boolean {
  return IDENTIFIER_RE.test(value);
}

function isValidGcpLabel(value: string): boolean {
  return GCP_LABEL_RE.test(value);
}

function encodeAndValidateHeaderSecret(value: string, label: string): Uint8Array {
  if (value.trim().length === 0) {
    throw LlmClientError.configuration(`${label} must not be empty or whitespace`);
  }
  const bytes = textEncoder.encode(value);
  for (const b of bytes) {
    if (b < 0x20 || b >= 0x7f) {
      bytes.fill(0);
      throw LlmClientError.configuration(
        `${label} must contain only printable ASCII characters (0x20..=0x7E)`,
      );
    }
  }
  if (value.startsWith(" ") || value.endsWith(" ")) {
    bytes.fill(0);
    throw LlmClientError.configuration(`${label} must not start or end with a space`);
  }
  return bytes;
}

/** Validated ASCII identifier matching `^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$`. */
export class CredentialRef {
  readonly value: string;

  private constructor(value: string) {
    this.value = value;
  }

  static create(raw: string): CredentialRef {
    if (!isValidIdentifier(raw)) {
      throw new ProfileValidationError({
        kind: "invalid_credential_ref",
        detail: "identifier must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$",
      });
    }
    return new CredentialRef(raw);
  }

  toString(): string {
    return this.value;
  }

  toJSON(): string {
    return this.value;
  }
}

export type ExposedCredential =
  | { readonly kind: "api_key"; readonly key: string }
  | { readonly kind: "oauth_bearer"; readonly token: string }
  | {
      readonly kind: "gcp_adc";
      readonly project: string;
      readonly location: string;
      readonly accessToken?: string;
    };

interface CredentialInternals {
  readonly expose: () => ExposedCredential;
  readonly hasGcpAccessToken: () => boolean;
  readonly clone: () => ProviderCredential;
}

/** Module-private registry so no Symbol property ever appears on ProviderCredential.prototype. */
const CREDENTIAL_INTERNALS = new WeakMap<ProviderCredential, CredentialInternals>();

/** @internal Package-only accessor for outbound HTTP adapters. Not re-exported from index.ts. */
export function exposeCredential(cred: ProviderCredential): ExposedCredential {
  const entry = CREDENTIAL_INTERNALS.get(cred);
  if (entry === undefined) {
    throw LlmClientError.configuration("invalid ProviderCredential instance");
  }
  return entry.expose();
}

/**
 * @internal Package-only check for `gcp_adc` access token presence without decoding secret bytes.
 * Not re-exported from index.ts.
 */
export function hasGcpAccessToken(cred: ProviderCredential): boolean {
  const entry = CREDENTIAL_INTERNALS.get(cred);
  if (entry === undefined) {
    return false;
  }
  return entry.hasGcpAccessToken();
}

/**
 * @internal Package-only helper that clones a `ProviderCredential` into a provider-owned copy
 * without decoding secret bytes into JS strings. Fails closed if the source credential is closed.
 * Not re-exported from index.ts.
 */
export function cloneCredential(credential: ProviderCredential): ProviderCredential {
  const entry = CREDENTIAL_INTERNALS.get(credential);
  if (entry === undefined) {
    throw LlmClientError.configuration("invalid ProviderCredential instance");
  }
  return entry.clone();
}

/**
 * Closed, redacting credential holding outbound provider auth material.
 *
 * Secret bytes are stored in a private `Uint8Array` and wiped to zero on `close()` on a
 * best-effort basis (note that immutable JS strings created while constructing outbound HTTP
 * headers cannot be overwritten in V8). `toString()`, `toJSON()`, and `util.inspect` always
 * emit `<redacted:kind>` and never expose secret material.
 */
export class ProviderCredential {
  readonly #kind: ProviderCredentialKind;
  #secretBytes: Uint8Array | null;
  readonly #project: string | undefined;
  readonly #location: string | undefined;
  #closed = false;

  private constructor(
    kind: ProviderCredentialKind,
    secretBytes: Uint8Array | null,
    project?: string,
    location?: string,
  ) {
    this.#kind = kind;
    this.#secretBytes = secretBytes;
    this.#project = project;
    this.#location = location;

    CREDENTIAL_INTERNALS.set(this, {
      expose: () => this.#expose(),
      hasGcpAccessToken: () =>
        !this.#closed && this.#kind === "gcp_adc" && this.#secretBytes !== null,
      clone: () => this.#clone(),
    });
  }

  static apiKey(key: string): ProviderCredential {
    if (typeof key !== "string") {
      throw LlmClientError.configuration("api_key must be a string");
    }
    const bytes = encodeAndValidateHeaderSecret(key, "api_key");
    return new ProviderCredential("api_key", bytes);
  }

  static oauthBearer(token: string): ProviderCredential {
    if (typeof token !== "string") {
      throw LlmClientError.configuration("oauth_bearer must be a string");
    }
    const bytes = encodeAndValidateHeaderSecret(token, "oauth_bearer");
    return new ProviderCredential("oauth_bearer", bytes);
  }

  static gcpAdc(
    project: string,
    location: string,
    accessToken?: string,
  ): ProviderCredential {
    if (typeof project !== "string" || !isValidGcpLabel(project)) {
      throw LlmClientError.configuration(
        "gcp_adc project must match ^[a-z0-9][a-z0-9-]{0,62}$",
      );
    }
    if (typeof location !== "string" || !isValidGcpLabel(location)) {
      throw LlmClientError.configuration(
        "gcp_adc location must match ^[a-z0-9][a-z0-9-]{0,62}$",
      );
    }
    let secretBytes: Uint8Array | null = null;
    if (accessToken !== undefined) {
      if (typeof accessToken !== "string") {
        throw LlmClientError.configuration("gcp_adc.access_token must be a string");
      }
      secretBytes = encodeAndValidateHeaderSecret(accessToken, "gcp_adc.access_token");
    }
    return new ProviderCredential("gcp_adc", secretBytes, project, location);
  }

  get kind(): ProviderCredentialKind {
    return this.#kind;
  }

  get isClosed(): boolean {
    return this.#closed;
  }

  /** Non-secret GCP project identifier for `gcp_adc` credentials (`undefined` for other kinds). */
  get gcpProject(): string | undefined {
    return this.#project;
  }

  /** Non-secret GCP location identifier for `gcp_adc` credentials (`undefined` for other kinds). */
  get gcpLocation(): string | undefined {
    return this.#location;
  }

  authMode(): ProviderAuthMode {
    switch (this.#kind) {
      case "api_key":
        return "api_key";
      case "oauth_bearer":
        return "oauth_bearer";
      case "gcp_adc":
        return "gcp_adc";
      default:
        return assertNever(this.#kind, "unhandled ProviderCredentialKind");
    }
  }

  redactedString(): string {
    switch (this.#kind) {
      case "api_key":
        return "<redacted:api_key>";
      case "oauth_bearer":
        return "<redacted:oauth_bearer>";
      case "gcp_adc":
        return "<redacted:gcp_adc>";
      default:
        return assertNever(this.#kind, "unhandled ProviderCredentialKind");
    }
  }

  /** Zeroizes the backing secret `Uint8Array` and marks the credential closed. */
  close(): void {
    if (this.#secretBytes !== null) {
      this.#secretBytes.fill(0);
      this.#secretBytes = null;
    }
    this.#closed = true;
  }

  [Symbol.dispose](): void {
    this.close();
  }

  toString(): string {
    return this.redactedString();
  }

  toJSON(): string {
    return this.redactedString();
  }

  [inspect.custom](): string {
    return this.redactedString();
  }

  #clone(): ProviderCredential {
    if (this.#closed) {
      throw LlmClientError.configuration("credential has been closed");
    }
    switch (this.#kind) {
      case "api_key":
        if (this.#secretBytes === null) {
          throw LlmClientError.configuration("api_key credential has no secret bytes");
        }
        return new ProviderCredential("api_key", new Uint8Array(this.#secretBytes));
      case "oauth_bearer":
        if (this.#secretBytes === null) {
          throw LlmClientError.configuration("oauth_bearer credential has no secret bytes");
        }
        return new ProviderCredential("oauth_bearer", new Uint8Array(this.#secretBytes));
      case "gcp_adc": {
        const copied = this.#secretBytes !== null ? new Uint8Array(this.#secretBytes) : null;
        return new ProviderCredential("gcp_adc", copied, this.#project, this.#location);
      }
      default:
        return assertNever(this.#kind, "unhandled ProviderCredentialKind");
    }
  }

  #expose(): ExposedCredential {
    if (this.#closed) {
      throw LlmClientError.configuration("credential has been closed");
    }
    switch (this.#kind) {
      case "api_key":
        if (this.#secretBytes === null) {
          throw LlmClientError.configuration("api_key credential has no secret bytes");
        }
        return { kind: "api_key", key: textDecoder.decode(this.#secretBytes) };
      case "oauth_bearer":
        if (this.#secretBytes === null) {
          throw LlmClientError.configuration("oauth_bearer credential has no secret bytes");
        }
        return { kind: "oauth_bearer", token: textDecoder.decode(this.#secretBytes) };
      case "gcp_adc": {
        const accessToken =
          this.#secretBytes !== null ? textDecoder.decode(this.#secretBytes) : undefined;
        return {
          kind: "gcp_adc",
          project: this.#project ?? "",
          location: this.#location ?? "",
          ...(accessToken !== undefined ? { accessToken } : {}),
        };
      }
      default:
        return assertNever(this.#kind, "unhandled ProviderCredentialKind");
    }
  }
}
