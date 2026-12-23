import { ProviderCredential } from "../credential.js";
import type { DecisionRequest, DecisionResponse } from "../decision.js";
import { LlmClientError, ProfileValidationError } from "../error.js";
import { assertNever } from "../exhaustive.js";
import { ProviderProfile, type ProviderKind, type ProviderProfileParams } from "../profile.js";
import { observed } from "../observer.js";
import { type ClientOptions, type Provider, resolveClientOptions } from "../provider.js";
import { AnthropicProvider } from "./anthropic.js";
import { GeminiProvider } from "./gemini.js";
import { OpenAiChatProvider, parseOpenRouterDecision } from "./openai_chat.js";
import { parseOpenAiDecision } from "./openai_decisions.js";
import { OpenAiResponsesProvider } from "./openai_responses.js";
import { parseSystemOneAnswer, SystemOneProvider } from "./system_one.js";

export {
  ANTHROPIC_DEFAULT_BASE_URL,
  ANTHROPIC_OAUTH_BETA,
  ANTHROPIC_VERSION,
  AnthropicProvider,
} from "./anthropic.js";
export { GEMINI_DEFAULT_BASE_URL, GeminiProvider } from "./gemini.js";
export { OPENROUTER_DEFAULT_BASE_URL, OpenAiChatProvider } from "./openai_chat.js";
export { OPENAI_DEFAULT_BASE_URL, OpenAiResponsesProvider } from "./openai_responses.js";
export { SYSTEM_ONE_DEFAULT_BASE_URL, SystemOneProvider } from "./system_one.js";

export type DirectFactoryOptions = ClientOptions & { readonly base_url?: string };

/**
 * Constructs the concrete `Provider` for any validated `ProviderProfile` and optional
 * `ProviderCredential`, failing closed on incompatible credential kinds.
 */
export function createProvider(
  profile: ProviderProfile,
  credential?: ProviderCredential | null,
  options: ClientOptions = {},
): Provider {
  const observer = resolveClientOptions(options).observer;
  const { observer: _wrapperOnly, ...adapterOptions } = options;
  const provider = buildProvider(profile, credential, adapterOptions);
  return observer === undefined ? provider : observed(provider, observer);
}

function buildProvider(
  profile: ProviderProfile,
  credential?: ProviderCredential | null,
  options: ClientOptions = {},
): Provider {
  const kind = profile.kind;
  switch (kind) {
    case "openai":
      return new OpenAiResponsesProvider(profile, credential, options);
    case "openai_compatible":
      return OpenAiChatProvider.newCompatible(profile, credential, options);
    case "openrouter":
      return OpenAiChatProvider.newOpenRouter(profile, credential, options);
    case "gemini":
      return new GeminiProvider(profile, credential, options);
    case "anthropic":
      return new AnthropicProvider(profile, credential, options);
    case "system_one":
      return new SystemOneProvider(profile, credential, options);
    default:
      return assertNever(kind, "unhandled ProviderKind");
  }
}

/**
 * The answer a provider of `kind` reads for `request` from the body of a `2xx` answer (`spec/v0.3.md` §7.6). A body
 * that breaks the rules is `parse`; a kind without a decider is `configuration`. Pure: it makes no call.
 */
export function parseDecision(
  kind: ProviderKind,
  request: DecisionRequest,
  body: Uint8Array,
): DecisionResponse {
  switch (kind) {
    case "system_one":
      return parseSystemOneAnswer(request, body);
    case "openrouter":
      return parseOpenRouterDecision(request, body);
    case "openai":
      return parseOpenAiDecision(request, body);
    case "openai_compatible":
    case "gemini":
    case "anthropic":
      throw LlmClientError.configuration(`provider kind ${kind} has no decider`);
    default:
      return assertNever(kind, "unhandled ProviderKind");
  }
}

function splitDirectFactoryOptions(options?: DirectFactoryOptions): {
  baseUrl: string | undefined;
  clientOptions: ClientOptions;
} {
  if (options === undefined) {
    return { baseUrl: undefined, clientOptions: {} };
  }
  if (typeof options !== "object" || options === null || Array.isArray(options)) {
    throw LlmClientError.configuration("DirectFactoryOptions must be a plain object");
  }
  const { base_url, ...rest } = options;
  if (base_url !== undefined && typeof base_url !== "string") {
    throw LlmClientError.configuration("DirectFactoryOptions.base_url must be a string");
  }
  return { baseUrl: base_url, clientOptions: rest };
}

function createProfileOrConfigError(params: ProviderProfileParams): ProviderProfile {
  try {
    return ProviderProfile.create(params);
  } catch (err) {
    if (err instanceof ProfileValidationError) {
      throw LlmClientError.configuration(err.message);
    }
    throw err;
  }
}

/** Direct factory for OpenAI (Responses API). Caller owns the returned provider and must close/dispose it. */
export function openai(apiKey: string, options?: DirectFactoryOptions): Provider {
  const { baseUrl, clientOptions } = splitDirectFactoryOptions(options);
  const profile = createProfileOrConfigError({
    id: "openai",
    kind: "openai",
    ...(baseUrl !== undefined ? { base_url: baseUrl } : {}),
  });
  const cred = ProviderCredential.apiKey(apiKey);
  try {
    return createProvider(profile, cred, clientOptions);
  } finally {
    cred.close();
  }
}

/** Direct factory for Google Gemini (Developer API). */
export function gemini(apiKey: string, options?: DirectFactoryOptions): Provider {
  const { baseUrl, clientOptions } = splitDirectFactoryOptions(options);
  const profile = createProfileOrConfigError({
    id: "gemini",
    kind: "gemini",
    ...(baseUrl !== undefined ? { base_url: baseUrl } : {}),
  });
  const cred = ProviderCredential.apiKey(apiKey);
  try {
    return createProvider(profile, cred, clientOptions);
  } finally {
    cred.close();
  }
}

/** Direct factory for Google Gemini on Vertex AI (`gcp_adc`; requires non-empty `accessToken`). */
export function geminiVertex(
  project: string,
  location: string,
  accessToken: string,
  options?: DirectFactoryOptions,
): Provider {
  if (typeof accessToken !== "string" || accessToken.trim().length === 0) {
    throw LlmClientError.configuration("geminiVertex requires a non-empty accessToken");
  }
  const { baseUrl, clientOptions } = splitDirectFactoryOptions(options);
  const profile = createProfileOrConfigError({
    id: "gemini-vertex",
    kind: "gemini",
    ...(baseUrl !== undefined ? { base_url: baseUrl } : {}),
  });
  const cred = ProviderCredential.gcpAdc(project, location, accessToken);
  try {
    return createProvider(profile, cred, clientOptions);
  } finally {
    cred.close();
  }
}

/** Direct factory for Anthropic (Messages API). */
export function anthropic(apiKey: string, options?: DirectFactoryOptions): Provider {
  const { baseUrl, clientOptions } = splitDirectFactoryOptions(options);
  const profile = createProfileOrConfigError({
    id: "anthropic",
    kind: "anthropic",
    ...(baseUrl !== undefined ? { base_url: baseUrl } : {}),
  });
  const cred = ProviderCredential.apiKey(apiKey);
  try {
    return createProvider(profile, cred, clientOptions);
  } finally {
    cred.close();
  }
}

/**
 * Direct factory for OpenRouter. The provider gives out a `chat` and, over OpenRouter's `/decisions` route, a
 * `decider` (`spec/v0.3.md` §7.6).
 */
export function openrouter(apiKey: string, options?: DirectFactoryOptions): Provider {
  const { baseUrl, clientOptions } = splitDirectFactoryOptions(options);
  const profile = createProfileOrConfigError({
    id: "openrouter",
    kind: "openrouter",
    ...(baseUrl !== undefined ? { base_url: baseUrl } : {}),
  });
  const cred = ProviderCredential.apiKey(apiKey);
  try {
    return createProvider(profile, cred, clientOptions);
  } finally {
    cred.close();
  }
}

/** Direct factory for OpenAI-compatible endpoints (omitting `apiKey` is allowed only on loopback). */
export function openaiCompatible(
  baseUrl: string,
  apiKey?: string,
  options?: ClientOptions,
): Provider {
  const profile = createProfileOrConfigError({
    id: "openai-compatible",
    kind: "openai_compatible",
    base_url: baseUrl,
  });
  if (apiKey === undefined) {
    return createProvider(profile, null, options);
  }
  const cred = ProviderCredential.apiKey(apiKey);
  try {
    return createProvider(profile, cred, options);
  } finally {
    cred.close();
  }
}

/** Direct factory for Azure OpenAI (Chat Completions + `/openai/models`). */
export function azureOpenai(
  endpoint: string,
  deployment: string,
  apiVersion: string,
  apiKey: string,
  options?: ClientOptions,
): Provider {
  const profile = createProfileOrConfigError({
    id: "azure-openai",
    kind: "openai_compatible",
    base_url: endpoint,
    deployment,
    api_version: apiVersion,
  });
  const cred = ProviderCredential.apiKey(apiKey);
  try {
    return createProvider(profile, cred, options);
  } finally {
    cred.close();
  }
}

/**
 * Direct factory for TypeSafe's System One decisions (`spec/v0.3.md` §7.6) at `https://api.typesafe.ai`, or a
 * server that speaks its protocol at `options.base_url`, such as a local one. Without an `apiKey` the `base_url`
 * must be an exact loopback address. The provider gives out a `decider` and no `chat`; an `oauth_bearer` token
 * goes through `createProvider`.
 */
export function systemOne(apiKey?: string, options?: DirectFactoryOptions): Provider {
  const { baseUrl, clientOptions } = splitDirectFactoryOptions(options);
  const profile = createProfileOrConfigError({
    id: "system-one",
    kind: "system_one",
    ...(baseUrl !== undefined ? { base_url: baseUrl } : {}),
  });
  if (apiKey === undefined) {
    return createProvider(profile, null, clientOptions);
  }
  const cred = ProviderCredential.apiKey(apiKey);
  try {
    return createProvider(profile, cred, clientOptions);
  } finally {
    cred.close();
  }
}
