import http from "node:http";
import https from "node:https";
import net from "node:net";
import type { AddressInfo } from "node:net";
import { afterEach, describe, expect, it, onTestFinished } from "vitest";
import {
  anthropic,
  collectStream,
  createRequest,
  gemini,
  geminiVertex,
  openai,
  openaiCompatible,
  openrouter,
  systemOne,
  userMessage,
  type ClientOptions,
} from "../src/index.js";
import { OPENROUTER_DEFAULT_BASE_URL } from "../src/adapters/index.js";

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

/** The port of a server that is closed, with its connections, when the test ends. */
async function listen(server: net.Server): Promise<number> {
  const sockets = new Set<net.Socket>();
  server.on("connection", (socket) => {
    sockets.add(socket);
    socket.on("error", () => {});
  });
  onTestFinished(() => {
    sockets.forEach((socket) => socket.destroy());
    server.close();
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  return (server.address() as AddressInfo).port;
}

const REQUEST = createRequest({ model: "m", messages: [userMessage("hi")], max_tokens: 16 });

// A proxy that opens no tunnel, or one whose far end stays silent, keeps Node's agent from handing over a socket. The
// signal and each timeout end the call all the same (spec §1.7, §6.1).
describe("a proxy that stalls", () => {
  const original = https.globalAgent;
  afterEach(() => {
    https.globalAgent = original;
  });

  const ends: [string, ClientOptions, boolean, object][] = [
    ["the signal", {}, true, { kind: "cancelled" }],
    ["the connect timeout", { connectTimeoutMs: 100 }, false, { kind: "upstream_timeout" }],
    ["the deadline of the call", { unaryDeadlineMs: 100, awaitingResponseMs: 100 }, false, { kind: "upstream_timeout" }],
  ];
  for (const opensTheTunnel of [false, true]) {
    for (const [what, options, cancels, expected] of ends) {
      it(`${what} ends a call, tunnel ${opensTheTunnel ? "opened" : "not opened"}`, { timeout: 4000 }, async () => {
        const proxy = net.createServer((socket) => {
          socket.once("data", () => {
            if (opensTheTunnel) {
              socket.write("HTTP/1.1 200 Connection established\r\n\r\n");
            }
          });
        });
        const HTTPS_PROXY = `http://127.0.0.1:${await listen(proxy)}`;
        https.globalAgent = new https.Agent({ proxyEnv: { HTTPS_PROXY } });
        using provider = openaiCompatible("https://gateway.example", "key", options);
        const signal = () => (cancels ? AbortSignal.timeout(100) : undefined);
        await expect(provider.chat!.dispatch(REQUEST, signal())).rejects.toMatchObject({ error: expected });
        const streamed = async () => collectStream(await provider.chat!.dispatchStream(REQUEST, signal()));
        await expect(streamed()).rejects.toMatchObject({ error: expected });
      });
    }
  }
});

// One limit for opening the connection, the tunnel and TLS included (spec §6.1): the tunnel opens late, and nothing
// answers the TLS handshake.
describe("the connect timeout", () => {
  const original = https.globalAgent;
  afterEach(() => {
    https.globalAgent = original;
  });

  it("is one limit for the tunnel and TLS", { timeout: 8000 }, async () => {
    const proxy = net.createServer((socket) => {
      socket.once("data", (head) => {
        if (head.toString("latin1").startsWith("CONNECT slow.example:443 ")) {
          setTimeout(() => socket.write("HTTP/1.1 200 Connection established\r\n\r\n"), 700);
        }
      });
    });
    const HTTPS_PROXY = `http://127.0.0.1:${await listen(proxy)}`;
    https.globalAgent = new https.Agent({ proxyEnv: { HTTPS_PROXY } });
    const call = async (host: string): Promise<number> => {
      using provider = openaiCompatible(`https://${host}`, "key", { connectTimeoutMs: 1000, unaryDeadlineMs: 5000 });
      const started = performance.now();
      await expect(provider.chat!.dispatch(REQUEST)).rejects.toMatchObject({
        error: { kind: "upstream_timeout", phase: "request_deadline" },
      });
      return performance.now() - started;
    };
    const [slow, silent] = await Promise.all([call("slow.example"), call("silent.example")]);
    expect(slow).toBeLessThan(1600);
    expect(silent).toBeLessThan(1600);
  });
});

describe("a server that switches protocols", () => {
  it("fails the call with http", { timeout: 4000 }, async () => {
    const server = net.createServer((socket) => {
      socket.once("data", () => {
        socket.write("HTTP/1.1 101 Switching Protocols\r\nupgrade: x\r\nconnection: upgrade\r\n\r\n");
      });
    });
    using provider = openaiCompatible(`http://127.0.0.1:${await listen(server)}`, "key");
    await expect(provider.chat!.dispatch(REQUEST)).rejects.toMatchObject({ error: { kind: "http" } });
  });
});
