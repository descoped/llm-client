import type { ProviderCredential } from "../credential.js";
import { assertNever } from "../exhaustive.js";
import type { ProviderProfile } from "../profile.js";
import type { ClientOptions, LlmProvider } from "../provider.js";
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

/**
 * Constructs the concrete `LlmProvider` for any validated `ProviderProfile` and optional
 * `ProviderCredential`, failing closed on incompatible credential kinds.
 */
export function createProvider(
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
