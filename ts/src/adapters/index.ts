import { ProviderCredential } from "../credential.js";
import { LlmClientError, ProfileValidationError } from "../error.js";
import { assertNever } from "../exhaustive.js";
import { ProviderProfile, type ProviderProfileParams } from "../profile.js";
import { observed } from "../observer.js";
import { type ClientOptions, type LlmProvider, resolveClientOptions } from "../provider.js";
import { AnthropicProvider } from "./anthropic.js";
import { GeminiProvider } from "./gemini.js";
import { OpenAiChatProvider } from "./openai_chat.js";
import { OpenAiResponsesProvider } from "./openai_responses.js";

export {
  ANTHROPIC_DEFAULT_BASE_URL,
  ANTHROPIC_OAUTH_BETA,
  ANTHROPIC_VERSION,
  AnthropicProvider,
} from "./anthropic.js";
export { GEMINI_DEFAULT_BASE_URL, GeminiProvider } from "./gemini.js";
export { OPENROUTER_DEFAULT_BASE_URL, OpenAiChatProvider } from "./openai_chat.js";
export { OPENAI_DEFAULT_BASE_URL, OpenAiResponsesProvider } from "./openai_responses.js";

export type DirectFactoryOptions = ClientOptions & { readonly base_url?: string };

/**
 * Constructs the concrete `LlmProvider` for any validated `ProviderProfile` and optional
 * `ProviderCredential`, failing closed on incompatible credential kinds.
 */
export function createProvider(
  profile: ProviderProfile,
  credential?: ProviderCredential | null,
  options: ClientOptions = {},
): LlmProvider {
  const observer = resolveClientOptions(options).observer;
  const { observer: _wrapperOnly, ...adapterOptions } = options;
  const provider = buildProvider(profile, credential, adapterOptions);
  return observer === undefined ? provider : observed(provider, observer);
}

function buildProvider(
  profile: ProviderProfile,
  credential?: ProviderCredential | null,
  options: ClientOptions = {},
): LlmProvider {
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
export function openai(apiKey: string, options?: DirectFactoryOptions): LlmProvider {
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
export function gemini(apiKey: string, options?: DirectFactoryOptions): LlmProvider {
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
): LlmProvider {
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
export function anthropic(apiKey: string, options?: DirectFactoryOptions): LlmProvider {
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

/** Direct factory for OpenRouter. */
export function openrouter(apiKey: string, options?: DirectFactoryOptions): LlmProvider {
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
): LlmProvider {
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
): LlmProvider {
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
