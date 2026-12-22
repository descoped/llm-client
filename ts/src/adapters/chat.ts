// The chat of every adapter (`spec/v0.3.md` §2.5): the pre-flight before any HTTP call, then the adapter's own
// request and answer.

import type { ProviderAuthMode } from "../credential.js";
import type { ProviderKind } from "../profile.js";
import {
  preflightCheck,
  refuseCancelledOrClosed,
  type Chat,
  type ChunkStream,
  type ResolvedClientOptions,
} from "../provider.js";
import type { ChatCapability, LlmRequest, LlmResponse } from "../types.js";

/** What the chat uses of its provider, which keeps the only copy of the secret and can be closed. */
export interface ChatConnection {
  readonly kind: ProviderKind;
  readonly authMode: ProviderAuthMode;
  readonly capabilities: ReadonlySet<ChatCapability>;
  readonly minOutputTokens: number;
  isClosed(): boolean;
  /** Sends a request that passed the pre-flight and reads the answer. */
  send(request: LlmRequest, signal: AbortSignal | undefined): Promise<LlmResponse>;
  /** Opens the stream of a request that passed the pre-flight. */
  sendStream(request: LlmRequest, signal: AbortSignal | undefined): Promise<ChunkStream>;
}

export class HttpChat implements Chat {
  readonly #connection: ChatConnection;

  constructor(connection: ChatConnection) {
    this.#connection = connection;
  }

  capabilities(): ReadonlySet<ChatCapability> {
    return new Set(this.#connection.capabilities);
  }

  minOutputTokens(): number {
    return this.#connection.minOutputTokens;
  }

  async dispatch(request: LlmRequest, signal?: AbortSignal): Promise<LlmResponse> {
    this.#preflight(request, false, signal);
    return this.#connection.send(request, signal);
  }

  async dispatchStream(request: LlmRequest, signal?: AbortSignal): Promise<ChunkStream> {
    this.#preflight(request, true, signal);
    return this.#connection.sendStream(request, signal);
  }

  /** The checks before any HTTP call, in the spec's order: cancelled, closed, then the request. */
  #preflight(request: LlmRequest, streaming: boolean, signal: AbortSignal | undefined): void {
    const connection = this.#connection;
    refuseCancelledOrClosed(signal, connection.isClosed());
    preflightCheck(this, connection.kind, connection.authMode, request, streaming, signal);
  }
}

/**
 * The capabilities a chat advertises: the caller's `chatCapabilitiesOverride` when it is set, an empty set
 * included, else the adapter's defaults.
 */
export function chatCapabilities(
  options: ResolvedClientOptions,
  defaults: readonly ChatCapability[],
): ReadonlySet<ChatCapability> {
  return new Set(options.chatCapabilitiesOverride ?? defaults);
}
