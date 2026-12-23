// A stream that its caller drops without closing it (`spec/v0.3.md` §6.2.5): once it is garbage-collected, its
// place is given back and its connection is closed.

import { getEventListeners } from "node:events";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { setFlagsFromString } from "node:v8";
import { runInNewContext } from "node:vm";
import { expect, it, vi } from "vitest";
import { type AttemptOutcome, createRequest, openaiCompatible, type Provider } from "../src/index.js";

const REQUEST = createRequest({
  model: "m",
  max_tokens: 16,
  messages: [{ role: "user", content: [{ kind: "text", text: "ping" }] }],
});

/** Opens a stream and keeps no reference to it. */
async function openAndDrop(provider: Provider, signal: AbortSignal | undefined): Promise<void> {
  await provider.chat!.dispatchStream(REQUEST, signal);
}

it.each([
  ["without a signal", undefined],
  ["with a signal that lives on", new AbortController().signal],
])("a stream that is garbage-collected releases its permit and closes its connection, %s", async (_name, signal) => {
  setFlagsFromString("--expose-gc");
  const collect = runInNewContext("gc") as () => void;
  const closed = vi.fn();
  const server = createServer((_req, res) => {
    res.on("close", closed);
    res.writeHead(200, { "content-type": "text/event-stream" });
    res.write('data: {"choices":[{"index":0,"delta":{"content":"a"}}]}\n\n');
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const outcomes: AttemptOutcome[] = [];
  const onCallEnd = vi.fn();
  using provider = openaiCompatible(`http://127.0.0.1:${(server.address() as AddressInfo).port}`, undefined, {
    limiter: { acquire: async () => ({ release: (outcome) => outcomes.push(outcome) }) },
    observer: { onAttemptEnd: () => {}, onCallEnd },
  });
  try {
    await openAndDrop(provider, signal);
    await vi.waitFor(
      () => {
        collect();
        expect(outcomes).toHaveLength(1);
        expect(closed).toHaveBeenCalledOnce();
      },
      { timeout: 4000, interval: 50 },
    );
    expect(outcomes[0]!.error?.kind).toBe("cancelled");
    expect(onCallEnd).not.toHaveBeenCalled();
    if (signal !== undefined) {
      expect(getEventListeners(signal, "abort")).toEqual([]);
    }
  } finally {
    server.closeAllConnections();
    server.close();
  }
});

// Each of these keeps no reference to the stream or its iterator while a read waits.
it.each<readonly [string, (provider: Provider) => Promise<unknown>]>([
  [
    "read through a promise",
    async (provider) => {
      const chunks = (await provider.chat!.dispatchStream(REQUEST))[Symbol.asyncIterator]();
      await chunks.next();
      return chunks.next().then((read) => read.value);
    },
  ],
  [
    "copied",
    async (provider) => {
      const copy = { ...(await provider.chat!.dispatchStream(REQUEST)) };
      for await (const chunk of copy) {
        if (chunk.kind === "text_delta") return chunk;
      }
      return undefined;
    },
  ],
])("a stream that is %s is not collected while a read waits", async (_name, read) => {
  setFlagsFromString("--expose-gc");
  const collect = runInNewContext("gc") as () => void;
  const server = createServer((_req, res) => {
    res.writeHead(200, { "content-type": "text/event-stream" });
    res.flushHeaders();
    setTimeout(() => {
      res.end('data: {"choices":[{"index":0,"delta":{"content":"a"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n');
    }, 500);
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  using provider = openaiCompatible(`http://127.0.0.1:${(server.address() as AddressInfo).port}`);
  const collecting = setInterval(collect, 20);
  try {
    await expect(read(provider)).resolves.toEqual({ kind: "text_delta", text: "a" });
  } finally {
    clearInterval(collecting);
    server.closeAllConnections();
    server.close();
  }
});
