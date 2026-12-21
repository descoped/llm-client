import http from "node:http";
import net from "node:net";
import type { AddressInfo } from "node:net";
import { afterEach, describe, expect, it } from "vitest";
import { createRequest, openaiCompatible, userMessage } from "../src/index.js";

// A plain http:// request (loopback only) goes direct, never through a proxy (spec §6.1). Node
// gives `http.globalAgent` a proxy from HTTP_PROXY under NODE_USE_ENV_PROXY=1 or --use-env-proxy;
// the test installs the same proxy-aware agent in-process.
describe("loopback http:// and proxies", () => {
  const original = http.globalAgent;
  afterEach(() => {
    http.globalAgent = original;
  });

  it("sends a loopback http:// request direct, not through the global agent's proxy", async () => {
    let proxied = 0;
    const proxy = net.createServer((socket) => {
      proxied += 1;
      socket.destroy();
    });
    const seen: string[] = [];
    const server = http.createServer((req, res) => {
      seen.push(`${req.method} ${req.url}`);
      res.writeHead(500, { "content-length": "0" }).end();
    });
    await new Promise<void>((resolve) => proxy.listen(0, "127.0.0.1", resolve));
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    try {
      const proxyPort = (proxy.address() as AddressInfo).port;
      const serverPort = (server.address() as AddressInfo).port;
      http.globalAgent = new http.Agent({
        proxyEnv: { HTTP_PROXY: `http://127.0.0.1:${proxyPort}` },
      });
      const provider = openaiCompatible(`http://127.0.0.1:${serverPort}`, "sk-canary-proxy");
      await expect(
        provider.chat!.dispatch(
          createRequest({ model: "m", messages: [userMessage("hi")], max_tokens: 16 }),
        ),
      ).rejects.toThrow();
      expect(proxied).toBe(0);
      expect(seen).toEqual(["POST /v1/chat/completions"]);
    } finally {
      proxy.close();
      server.close();
    }
  });
});
