import { createPrivateKey, X509Certificate } from "node:crypto";
import https from "node:https";
import { createSecureContext } from "node:tls";
import { inspect } from "node:util";
import { LlmClientError } from "./error.js";
import type { ProviderProfile } from "./profile.js";

const CERTIFICATE = "CERTIFICATE";
/** The unencrypted private keys: PKCS#8, PKCS#1 and SEC1. */
const PRIVATE_KEYS: ReadonlySet<string> = new Set(["PRIVATE KEY", "RSA PRIVATE KEY", "EC PRIVATE KEY"]);
/** OpenSSL writes it before an EC key; the key names its curve itself. */
const EC_PARAMETERS = "EC PARAMETERS";

/** What a TLS context takes of a `ClientIdentity`. The key is the identity's own copy, not one more. */
interface IdentityMaterial {
  readonly certificateChainPem: string;
  readonly privateKeyPem: Buffer;
}

/** Reads a `ClientIdentity` for this module alone; a closed one is refused. */
let expose: (identity: ClientIdentity) => IdentityMaterial;

/**
 * The certificate and private key a provider presents to a server that asks for a client certificate
 * (`spec/v0.3.md` §6.6).
 *
 * The key is stored in a private buffer and wiped to zero on `close()`; the string it came in is the caller's, and
 * no library can wipe it. `toString()`, `toJSON()` and `util.inspect` always emit `<redacted:client_identity>`.
 * A provider reads the identity once, when it is built, so it may be closed right after.
 */
export class ClientIdentity {
  readonly #certificateChainPem: string;
  #privateKeyPem: Buffer | null;

  static {
    expose = (identity) => identity.#expose();
  }

  private constructor(certificateChainPem: string, privateKeyPem: Buffer) {
    this.#certificateChainPem = certificateChainPem;
    this.#privateKeyPem = privateKeyPem;
  }

  /**
   * `certificateChainPem` starts with the client's own certificate; `privateKeyPem` is its unencrypted key as
   * PKCS#8, PKCS#1 or SEC1.
   */
  static fromPem(certificateChainPem: string, privateKeyPem: string): ClientIdentity {
    const chain = readCertificates("ClientIdentity.certificateChainPem", certificateChainPem);
    if (typeof privateKeyPem !== "string") {
      throw refused("ClientIdentity.privateKeyPem", "must be a string");
    }
    const given = Buffer.from(privateKeyPem, "utf8");
    try {
      const key = readPrivateKey(given);
      if (!isKeyOf(chain[0]!, key)) {
        throw refused("ClientIdentity.privateKeyPem", "does not belong to the first certificate of the chain");
      }
      return new ClientIdentity(chain.join(""), Buffer.from(key));
    } finally {
      given.fill(0);
    }
  }

  get isClosed(): boolean {
    return this.#privateKeyPem === null;
  }

  redactedString(): string {
    return "<redacted:client_identity>";
  }

  /** Zeroizes the private key and marks the identity closed. */
  close(): void {
    this.#privateKeyPem?.fill(0);
    this.#privateKeyPem = null;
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

  #expose(): IdentityMaterial {
    if (this.#privateKeyPem === null) {
      throw refused("ClientOptions.clientIdentity", "has been closed");
    }
    return { certificateChainPem: this.#certificateChainPem, privateKeyPem: this.#privateKeyPem };
  }
}

/** The error of an unusable option. It never holds any of the option's text, nor what Node says about it. */
function refused(option: string, rule: string): LlmClientError {
  return LlmClientError.configuration(`${option} ${rule}`);
}

/** A byte order mark, as UTF-8. It would hide the first block. */
const BYTE_ORDER_MARK = Buffer.from("\uFEFF", "utf8");

/** One block of PEM text, its `BEGIN` and `END` lines included. */
interface PemBlock {
  readonly label: string;
  readonly bytes: Buffer;
}

/**
 * The blocks of `pem`, in order, as views of it; the text outside them is ignored. `undefined` when a block is cut off
 * or indented. No line of a block's content becomes a string, which could not be wiped.
 */
function readPemBlocks(pem: Buffer): readonly PemBlock[] | undefined {
  const blocks: PemBlock[] = [];
  let open: { readonly label: string; readonly start: number } | undefined;
  let end: number;
  const first = pem.subarray(0, BYTE_ORDER_MARK.length).equals(BYTE_ORDER_MARK) ? BYTE_ORDER_MARK.length : 0;
  for (let start = first; start < pem.length; start = end) {
    const newline = pem.indexOf("\n", start);
    end = newline === -1 ? pem.length : newline + 1;
    const line = pem.subarray(start, end);
    if (!line.includes("-----")) {
      continue;
    }
    const text = line.toString("latin1").trimEnd();
    const [, edge, label] = /^-----(BEGIN|END) (.+)-----$/.exec(text) ?? [];
    if (edge === "BEGIN" && open === undefined) {
      open = { label: label!, start };
    } else if (edge === "END" && open?.label === label) {
      blocks.push({ label: label!, bytes: pem.subarray(open!.start, end) });
      open = undefined;
    } else if (edge !== undefined || open !== undefined || text.trimStart().startsWith("-----BEGIN ")) {
      return undefined;
    }
  }
  return open === undefined ? blocks : undefined;
}

/**
 * The certificates of `pem`, at least one and every one readable. Node itself leaves out a trust anchor it cannot
 * read, and takes a text without any for the default roots.
 */
function readCertificates(option: string, pem: unknown): X509Certificate[] {
  if (typeof pem !== "string") {
    throw refused(option, "must be a string");
  }
  const blocks = readPemBlocks(Buffer.from(pem, "utf8"));
  if (blocks === undefined) {
    throw refused(option, "holds a block that cannot be read");
  }
  if (blocks.length === 0 || blocks.some(({ label }) => label !== CERTIFICATE)) {
    throw refused(option, "must be one or more PEM certificates");
  }
  try {
    return blocks.map(({ bytes }) => new X509Certificate(bytes));
  } catch {
    throw refused(option, "holds a certificate that cannot be read");
  }
}

/** The one private key of `pem`, as a view of it. */
function readPrivateKey(pem: Buffer): Buffer {
  const [key, ...more] = (readPemBlocks(pem) ?? []).filter(({ label }) => label !== EC_PARAMETERS);
  if (key === undefined || more.length > 0 || !PRIVATE_KEYS.has(key.label)) {
    throw refused("ClientIdentity.privateKeyPem", "must be one unencrypted private key");
  }
  return key.bytes;
}

/** Whether `key` is the private key of `certificate`. OpenSSL's older encrypted form keeps the label of a plain key. */
function isKeyOf(certificate: X509Certificate, key: Buffer): boolean {
  let privateKey;
  try {
    // Without a passphrase an encrypted key fails; Node never asks for one.
    privateKey = createPrivateKey(key);
  } catch {
    throw refused("ClientIdentity.privateKeyPem", "holds a key that is encrypted or cannot be read");
  }
  return certificate.checkPrivateKey(privateKey);
}

/**
 * The agent of a provider with trust anchors or a client identity, whose connections no other provider uses;
 * `undefined` with neither. The PEM text goes into a TLS context, not into the options of a request, which Node keeps
 * as the name of each connection.
 */
export function tlsAgent(
  profile: ProviderProfile,
  trustAnchorsPem: string | undefined,
  clientIdentity: ClientIdentity | undefined,
): https.Agent | undefined {
  if (trustAnchorsPem === undefined && clientIdentity === undefined) {
    return undefined;
  }
  if (profile.baseUrl?.toLowerCase().startsWith("http://")) {
    throw refused("ClientOptions.trustAnchorsPem and clientIdentity", "have no effect on an http:// base URL");
  }
  const anchors =
    trustAnchorsPem === undefined
      ? undefined
      : readCertificates("ClientOptions.trustAnchorsPem", trustAnchorsPem).map(String);
  const identity = clientIdentity === undefined ? undefined : expose(clientIdentity);
  let secureContext;
  try {
    secureContext = createSecureContext({
      // An intermediate authority is a trust anchor of its own.
      ...(anchors === undefined ? {} : { ca: anchors, allowPartialTrustChain: true }),
      ...(identity === undefined ? {} : { cert: identity.certificateChainPem, key: identity.privateKeyPem }),
    });
  } catch {
    throw refused(
      identity === undefined ? "ClientOptions.trustAnchorsPem" : "ClientOptions.clientIdentity",
      "holds a certificate or key that Node's TLS does not take",
    );
  }
  return verifyingAgent({ secureContext });
}

/** The library's own default agent for each global agent, which an application may replace. */
const ownDefaultAgents = new WeakMap<https.Agent, https.Agent>();

/**
 * The agent of a provider without a TLS option: `undefined` for the global one, whose options win over those of a
 * request. When the application turned off verification there, it is one of the library that verifies.
 */
export function defaultAgent(): https.Agent | undefined {
  const { options } = https.globalAgent;
  // Node reads a key that is there but undefined as the setting of NODE_TLS_REJECT_UNAUTHORIZED.
  if (!("rejectUnauthorized" in options) || options.rejectUnauthorized === true) {
    return undefined;
  }
  let own = ownDefaultAgents.get(https.globalAgent);
  if (own === undefined) {
    own = verifyingAgent({});
    ownDefaultAgents.set(https.globalAgent, own);
  }
  return own;
}

/** An agent that verifies the server and is in all else as the global one, its proxy included. */
function verifyingAgent(options: https.AgentOptions): https.Agent {
  const { scheduling, timeout, proxyEnv } = https.globalAgent.options;
  return new https.Agent({ keepAlive: true, scheduling, timeout, proxyEnv, ...options, rejectUnauthorized: true });
}
