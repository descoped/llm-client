import http from "node:http";
import https from "node:https";
import net from "node:net";
import type { AddressInfo } from "node:net";
import { afterEach, describe, expect, it } from "vitest";
import {
  anthropic,
  createRequest,
  gemini,
  geminiVertex,
  openai,
  openaiCompatible,
  openrouter,
  OPENROUTER_DEFAULT_BASE_URL,
  systemOne,
  userMessage,
} from "../src/index.js";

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

// Without a base_url every provider kind calls its own vendor's host (spec §7). A loopback proxy records the host each
// call asks for and refuses the tunnel, so nothing leaves the machine.
describe("default hosts", () => {
  const original = https.globalAgent;
  afterEach(() => {
    https.globalAgent = original;
  });

  it("calls the vendor's host when the profile has no base_url", async () => {
    const seen = new Set<string>();
    const proxy = http.createServer();
    proxy.on("connect", (req, socket) => {
      seen.add(req.url ?? "");
      socket.end("HTTP/1.1 502 Bad Gateway\r\ncontent-length: 0\r\n\r\n");
    });
    await new Promise<void>((resolve) => proxy.listen(0, "127.0.0.1", resolve));
    try {
      const { port } = proxy.address() as AddressInfo;
      https.globalAgent = new https.Agent({ proxyEnv: { HTTPS_PROXY: `http://127.0.0.1:${port}` } });
      for (const [host, make] of [
        ["api.openai.com", () => openai("sk-canary")],
        ["generativelanguage.googleapis.com", () => gemini("canary")],
        ["api.anthropic.com", () => anthropic("sk-ant-canary")],
        ["openrouter.ai", () => openrouter("sk-or-canary")],
        ["api.typesafe.ai", () => systemOne("ts-canary")],
        ["europe-west4-aiplatform.googleapis.com", () => geminiVertex("p", "europe-west4", "ya29.canary")],
        ["aiplatform.googleapis.com", () => geminiVertex("p", "global", "ya29.canary")],
      ] as const) {
        seen.clear();
        using provider = make();
        if (provider.chat) {
          const request = createRequest({ model: "m", messages: [userMessage("hi")], max_tokens: 16 });
          await expect(provider.chat.dispatch(request)).rejects.toThrow();
        }
        // On Vertex this is refused before the network.
        await expect(provider.listModels()).rejects.toThrow();
        expect([...seen]).toEqual([`${host}:443`]);
      }
    } finally {
      proxy.close();
    }
    expect(OPENROUTER_DEFAULT_BASE_URL).toBe("https://openrouter.ai/api/v1");
  });
});
