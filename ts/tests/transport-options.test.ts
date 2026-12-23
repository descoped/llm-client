import { AsyncLocalStorage } from "node:async_hooks";
import { execFileSync, spawn } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import http from "node:http";
import https from "node:https";
import net, { type AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import tls, { type TLSSocket } from "node:tls";
import { fileURLToPath } from "node:url";
import { inspect } from "node:util";
import { describe, expect, it, onTestFinished, vi } from "vitest";
import { HttpEgress } from "../src/egress.js";
import {
  ClientIdentity,
  collectStream,
  createProvider,
  createRequest,
  LlmClientError,
  ProviderCredential,
  ProviderProfile,
  resolveClientOptions,
  userMessage,
  type AttemptOutcome,
  type ClientOptions,
  type Provider,
  type TraceContext,
} from "../src/index.js";

const TS_ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const pem = (name: string): string => readFileSync(join(TS_ROOT, "../tck/tls", name), "utf8");
const AUTHORITY = pem("authority.pem");
const REQUEST = createRequest({ model: "m", messages: [userMessage("hi")], max_tokens: 16 });
const ANSWER = JSON.stringify({ choices: [{ message: { content: "ok" }, finish_reason: "stop" }] });

/** An RSA key of 512 bits, which belongs to its certificate and which no TLS library takes. Public test data. */
const RSA_512_CERTIFICATE = `-----BEGIN CERTIFICATE-----
MIIBSTCB9KADAgECAhQt9G7k/csPCrEMIa69871DeOtopjANBgkqhkiG9w0BAQsF
ADAMMQowCAYDVQQDDAFjMCAXDTI2MTIyMzAyMzUzNFoYDzIxMjYxMTI5MDIzNTM0
WjAMMQowCAYDVQQDDAFjMFwwDQYJKoZIhvcNAQEBBQADSwAwSAJBANhKeervHXLW
TPSCqi8+oWwvg5O37ZS2kbeBGFBuHHruiKFzRBP8ysCYslqizTQFoYAjqsz+8jzg
lPyHVmd4f5ECAwEAAaMsMCowHQYDVR0OBBYEFCLqUfNEmXMjIK9fc3YJun24pMVc
MAkGA1UdEwQCMAAwDQYJKoZIhvcNAQELBQADQQCZfxqbR5L2bLdWfenShi2s8fdM
juIxIOA/lmhr0wymW4zRa6DdGI6XuKSQz0YDtzNKQok4ciBfi45v8tKuq0V+
-----END CERTIFICATE-----
`;
const RSA_512_KEY = `-----BEGIN PRIVATE KEY-----
MIIBVQIBADANBgkqhkiG9w0BAQEFAASCAT8wggE7AgEAAkEA2Ep56u8dctZM9IKq
Lz6hbC+Dk7ftlLaRt4EYUG4ceu6IoXNEE/zKwJiyWqLNNAWhgCOqzP7yPOCU/IdW
Z3h/kQIDAQABAkEA1BK6VgvcoRPU4s4Xljlfx5cS+U0Xy3/zgq02rO46SKE6pM+O
/x/+bPsM7gWgM5t9N7lXDUMnUwb4PEqBfa2iAQIhAO4+EPz1I7cIATRQtjEpjj9Y
rPX8gl2735Vp4UB9SybxAiEA6GmM1Zjgzrt7byqqYG3fkAD2FnPusB6TuTduUvqZ
IqECIQCAlArDGuJdo/pSa8UIn27gDVG7qL4LLJwsnWouTfDDYQIgDm4HPXfJdWx0
hHlsrKIFwGYe4VP/XNX5LAXCBsriWSECIGuRNAQ9SVLtMAmW3ynM1jpEuSjo3rMW
Ph396Gfmo6tT
-----END PRIVATE KEY-----
`;

const identity = (): ClientIdentity => ClientIdentity.fromPem(pem("client-ec.pem"), pem("client-ec.pkcs8.key"));

function build(baseUrl: string, options: ClientOptions): Provider {
  const profile = ProviderProfile.create({ id: "gateway", kind: "openai_compatible", base_url: baseUrl });
  using credential = ProviderCredential.apiKey("key");
  const provider = createProvider(profile, credential, options);
  onTestFinished(() => provider.close());
  return provider;
}

/** What `run` throws or rejects with, which must be an `LlmClientError`. */
async function failure(run: () => unknown): Promise<LlmClientError> {
  try {
    await run();
  } catch (err) {
    expect(err).toBeInstanceOf(LlmClientError);
    return err as LlmClientError;
  }
  throw new Error("nothing was refused");
}

async function listen(server: net.Server): Promise<number> {
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  onTestFinished(() => void server.close());
  return (server.address() as AddressInfo).port;
}

const answer: http.RequestListener = (_req, res) => {
  res.writeHead(200, { "content-type": "application/json" }).end(ANSWER);
};

/** Serves `handler` over TLS and gives the base URL. */
async function serveTls(handler: http.RequestListener, options: https.ServerOptions = {}): Promise<string> {
  const server = https.createServer({ cert: pem("server.pem"), key: pem("server.key"), ...options }, handler);
  onTestFinished(() => server.closeAllConnections());
  return `https://127.0.0.1:${await listen(server)}`;
}

async function servePlain(handler: http.RequestListener): Promise<string> {
  return `http://127.0.0.1:${await listen(http.createServer(handler))}`;
}

/** Answers like a proxy that opens the tunnel a client asks for, and counts them. */
async function serveProxy(): Promise<{ readonly url: string; readonly tunnels: string[] }> {
  const tunnels: string[] = [];
  const proxy = http.createServer();
  proxy.on("connect", (req, socket) => {
    tunnels.push(req.url!);
    const upstream = net.connect(Number(req.url!.split(":")[1]), "127.0.0.1", () => {
      socket.write("HTTP/1.1 200 Connection established\r\n\r\n");
      upstream.pipe(socket).pipe(upstream);
    });
    upstream.on("error", () => socket.destroy());
    socket.on("error", () => upstream.destroy());
  });
  return { url: `http://127.0.0.1:${await listen(proxy)}`, tunnels };
}

// The shared cases hold what every language refuses (vectors/client-tls) and the handshakes (wire/transport).
describe("ClientIdentity", () => {
  it("prints redacted, and says whether it is closed", () => {
    const own = identity();
    expect(`${own} ${inspect(own)} ${JSON.stringify(own)}`).toBe(
      '<redacted:client_identity> <redacted:client_identity> "<redacted:client_identity>"',
    );
    expect(inspect({ clientIdentity: own })).toBe("{ clientIdentity: <redacted:client_identity> }");
    expect(own.isClosed).toBe(false);
    own.close();
    own.close();
    expect(own.isClosed).toBe(true);
  });

  it("wipes the bytes it read the key from, and its own copy when it is closed", () => {
    const fill = vi.spyOn(Buffer.prototype, "fill");
    onTestFinished(() => fill.mockRestore());
    const key = pem("client-ec.pkcs8.key");
    const own = ClientIdentity.fromPem(pem("client-ec.pem"), `text around it\n${key}`);
    own.close();
    const wiped = fill.mock.contexts as Buffer[];
    expect(wiped.map((buffer) => buffer.length)).toEqual([key.length + 15, key.length]);
    expect(wiped.every((buffer) => buffer.every((byte) => byte === 0))).toBe(true);
  });

  it("names the option in a refusal, and shows none of its text", async () => {
    const chain = pem("client-ec.pem");
    const key = pem("client-ec.pkcs8.key");
    const lines = (text: string): string[] => text.split("\n").filter((line) => line.length > 30);
    for (const [given, option] of [
      [["", key], "certificateChainPem"],
      [[key, key], "certificateChainPem"],
      [[`${chain}${chain.slice(28)}`, key], "certificateChainPem"],
      [[chain.replace("\n", ""), key], "certificateChainPem"],
      [[` ${chain}`, key], "certificateChainPem"],
      [[7, key], "certificateChainPem"],
      [[chain, ""], "privateKeyPem"],
      [[chain, key + key], "privateKeyPem"],
      [[chain, pem("client-ec.encrypted.key")], "privateKeyPem"],
      [[chain, pem("client-ec.encrypted-sec1.key")], "privateKeyPem"],
      [[chain, pem("server.key")], "privateKeyPem"],
      [[chain, key.replace("\nM", "\nN")], "privateKeyPem"],
      [[chain, undefined], "privateKeyPem"],
    ] as const) {
      const error = await failure(() => ClientIdentity.fromPem(given[0] as string, given[1] as string));
      expect(error.kind).toBe("configuration");
      expect(error.message).toContain(`ClientIdentity.${option}`);
      const text = inspect(error, { depth: 9 });
      for (const line of [...lines(chain), ...lines(String(given[1]))]) {
        expect(text).not.toContain(line);
      }
    }
  });

  it("takes a key without a line break at its end, and one with text around it", () => {
    const key = pem("client-ec.sec1.key");
    expect(() => ClientIdentity.fromPem(pem("client-ec.pem"), key.trimEnd()).close()).not.toThrow();
    expect(() => ClientIdentity.fromPem(pem("client-ec.pem"), `# clé\n${key}# end\n`).close()).not.toThrow();
  });
});

describe("trustAnchorsPem and clientIdentity", () => {
  it("refuses a value of another type, with configuration", async () => {
    for (const [option, value] of [
      ["trustAnchorsPem", null],
      ["trustAnchorsPem", [AUTHORITY]],
      ["clientIdentity", null],
      ["clientIdentity", { certificateChainPem: "", privateKeyPem: "" }],
      ["traceContext", null],
      ["traceContext", { traceparent: "00" }],
    ] as const) {
      const error = await failure(() => build("https://127.0.0.1:1", { [option]: value } as ClientOptions));
      expect(error.kind).toBe("configuration");
      expect(error.message).toContain(`ClientOptions.${option}`);
    }
  });

  it("names trustAnchorsPem in the refusal of its text", async () => {
    for (const trustAnchorsPem of ["", "no PEM", pem("server.key"), `${AUTHORITY}${AUTHORITY.slice(0, 200)}`]) {
      const error = await failure(() => build("https://127.0.0.1:1", { trustAnchorsPem }));
      expect(error.kind).toBe("configuration");
      expect(error.message).toContain("ClientOptions.trustAnchorsPem");
    }
  });

  it("ignores a block that is commented out, and refuses an indented one", async () => {
    const other = pem("other-authority.pem");
    const commented = other.trimEnd().replace(/^/gm, "# ");
    const trustAnchorsPem = `see -----BEGIN CERTIFICATE----- below\n${commented}\n${AUTHORITY}`;
    expect(() => build("https://127.0.0.1:1", { trustAnchorsPem })).not.toThrow();
    const indented = `${other.replace(/^(?=.)/gm, " ")}${AUTHORITY}`;
    const error = await failure(() => build("https://127.0.0.1:1", { trustAnchorsPem: indented }));
    expect(error.kind).toBe("configuration");
  });

  it("refuses an identity that Node's TLS does not take when the provider is built", async () => {
    using clientIdentity = ClientIdentity.fromPem(RSA_512_CERTIFICATE, RSA_512_KEY);
    const error = await failure(() => build("https://127.0.0.1:1", { clientIdentity }));
    expect(error.kind).toBe("configuration");
    expect(error.message).toContain("ClientOptions.clientIdentity");
  });

  it("refuses a closed client identity", async () => {
    const clientIdentity = identity();
    clientIdentity.close();
    const error = await failure(() => build("https://127.0.0.1:1", { clientIdentity }));
    expect(error.kind).toBe("configuration");
    expect(error.message).toBe("configuration error: ClientOptions.clientIdentity has been closed");
  });

  it("lets the caller close the client identity once the provider is built", async () => {
    const subjects: string[] = [];
    const baseUrl = await serveTls(
      (req, res) => {
        subjects.push((req.socket as TLSSocket).getPeerCertificate().fingerprint256);
        // A connection of its own for the next call, so that it presents the certificate again.
        res.setHeader("connection", "close");
        answer(req, res);
      },
      { requestCert: true, rejectUnauthorized: true, ca: AUTHORITY },
    );
    const clientIdentity = identity();
    const provider = build(baseUrl, { trustAnchorsPem: AUTHORITY, clientIdentity });
    clientIdentity.close();
    await provider.chat!.dispatch(REQUEST);
    await provider.chat!.dispatch(REQUEST);
    expect(subjects).toHaveLength(2);
    expect(subjects[0]).toMatch(/^[0-9A-F]{2}(:[0-9A-F]{2}){31}$/);
    expect(subjects[1]).toBe(subjects[0]);
  });

  it("keeps neither TLS option in the options of the provider", () => {
    using clientIdentity = identity();
    const profile = ProviderProfile.create({ id: "g", kind: "openai_compatible", base_url: "https://127.0.0.1" });
    const given: ClientOptions = { trustAnchorsPem: AUTHORITY, clientIdentity };
    const kept = new HttpEgress(resolveClientOptions(given), profile, () => undefined).options;
    expect(Object.keys(resolveClientOptions(given))).toContain("trustAnchorsPem");
    expect(Object.keys(kept)).toContain("connectTimeoutMs");
    expect(Object.keys(kept)).not.toContain("trustAnchorsPem");
    expect(Object.keys(kept)).not.toContain("clientIdentity");
  });

  it("shares connections within a provider and with no other", async () => {
    const ports: Array<number | undefined> = [];
    const baseUrl = await serveTls((req, res) => {
      ports.push(req.socket.remotePort);
      answer(req, res);
    });
    const first = build(baseUrl, { trustAnchorsPem: AUTHORITY });
    const second = build(baseUrl, { trustAnchorsPem: AUTHORITY });
    for (const provider of [first, first, second]) {
      await provider.chat!.dispatch(REQUEST);
    }
    expect(ports[1]).toBe(ports[0]);
    expect(ports[2]).not.toBe(ports[0]);
  });

  it("lets a call that was sent finish after the provider is closed", async () => {
    const baseUrl = await serveTls((req, res) => {
      provider.close();
      setTimeout(() => answer(req, res), 50);
    });
    const provider = build(baseUrl, { trustAnchorsPem: AUTHORITY });
    expect((await provider.chat!.dispatch(REQUEST)).content).toEqual([{ kind: "text", text: "ok" }]);
  });

  it("applies to the server behind the proxy of the environment", async () => {
    const original = https.globalAgent;
    onTestFinished(() => {
      https.globalAgent = original;
    });
    const { url, tunnels } = await serveProxy();
    https.globalAgent = new https.Agent({ proxyEnv: { HTTPS_PROXY: url } });
    const baseUrl = await serveTls(answer, { requestCert: true, rejectUnauthorized: true, ca: AUTHORITY });
    const provider = build(baseUrl, { trustAnchorsPem: AUTHORITY, clientIdentity: identity() });
    await provider.chat!.dispatch(REQUEST);
    const other = build(baseUrl, { trustAnchorsPem: pem("other-authority.pem"), clientIdentity: identity() });
    expect((await failure(() => other.chat!.dispatch(REQUEST))).kind).toBe("http");
    expect(tunnels).toEqual([baseUrl.slice(8), baseUrl.slice(8)]);
  });

  // `tls.setDefaultCACertificates` came with Node 24.5.
  it.skipIf(!("setDefaultCACertificates" in tls))("replaces the default roots with the trust anchors", async () => {
    const roots = tls.getCACertificates("default");
    onTestFinished(() => tls.setDefaultCACertificates(roots));
    tls.setDefaultCACertificates([AUTHORITY]);
    const baseUrl = await serveTls(answer);
    await build(baseUrl, {}).chat!.dispatch(REQUEST);
    const other = build(baseUrl, { trustAnchorsPem: pem("other-authority.pem") });
    expect((await failure(() => other.chat!.dispatch(REQUEST))).kind).toBe("http");
  });

  it("does not count the wait for a socket of the global agent as connecting", async () => {
    const original = https.globalAgent;
    onTestFinished(() => {
      https.globalAgent = original;
    });
    https.globalAgent = new https.Agent({ ca: AUTHORITY, maxSockets: 1 });
    const waiting: http.ServerResponse[] = [];
    const baseUrl = await serveTls((_req, res) => void waiting.push(res));
    const first = build(baseUrl, {}).chat!.dispatch(REQUEST);
    await vi.waitFor(() => expect(waiting).toHaveLength(1));
    const second = build(baseUrl, { connectTimeoutMs: 200 }).chat!.dispatch(REQUEST);
    await sleep(400);
    waiting[0]!.end(ANSWER);
    await first;
    await vi.waitFor(() => expect(waiting).toHaveLength(2));
    waiting[1]!.end(ANSWER);
    expect((await second).content).toHaveLength(1);
  });

  // Both settings are those of the whole process, so a process of its own has them. A plain request of that process
  // shows that verification is off.
  it("verifies the server also when the process turned verification off", async () => {
    const scratch = mkdtempSync(join(tmpdir(), "llm-client-tls-"));
    onTestFinished(() => rmSync(scratch, { recursive: true, force: true }));
    const tsc = join(TS_ROOT, "node_modules/.bin/tsc");
    execFileSync(tsc, ["-p", join(TS_ROOT, "tsconfig.build.json"), "--outDir", join(scratch, "dist")]);
    writeFileSync(join(scratch, "package.json"), '{"type":"module"}');
    writeFileSync(
      join(scratch, "child.js"),
      `import https from "node:https";
import { createRequest, openaiCompatible, userMessage } from "./dist/index.js";
const [baseUrl, trustAnchorsPem, ...proxies] = process.argv.slice(2);
const status = await new Promise((resolve, reject) => {
  https.get(baseUrl, (res) => resolve(res.resume().statusCode)).on("error", reject);
});
const outcomes = [status];
async function call(options) {
  using provider = openaiCompatible(baseUrl, "key", options);
  const request = createRequest({ model: "m", messages: [userMessage("hi")], max_tokens: 16 });
  outcomes.push(await provider.chat.dispatch(request).then(() => "ok", (err) => err.kind));
}
for (const [options, agentOptions] of [
  [{}, {}],
  [{ trustAnchorsPem }, {}],
  [{}, { rejectUnauthorized: undefined }],
  [{}, { rejectUnauthorized: false }],
]) {
  Object.assign(https.globalAgent.options, agentOptions);
  await call(options);
}
// An application may replace the agent: the proxy is that of the present one.
for (const proxy of proxies) {
  https.globalAgent = new https.Agent({ proxyEnv: { HTTPS_PROXY: proxy }, rejectUnauthorized: false });
  await call({});
}
console.log(JSON.stringify(outcomes));
`,
    );
    let requests = 0;
    const baseUrl = await serveTls((req, res) => {
      requests += 1;
      answer(req, res);
    });
    const proxies = [await serveProxy(), await serveProxy()];
    const args = [join(scratch, "child.js"), baseUrl, pem("other-authority.pem"), ...proxies.map(({ url }) => url)];
    const child = spawn(process.execPath, args, {
      env: { ...process.env, NODE_TLS_REJECT_UNAUTHORIZED: "0" },
      stdio: ["ignore", "pipe", "inherit"],
    });
    onTestFinished(() => void child.kill());
    let printed = "";
    child.stdout.setEncoding("utf8").on("data", (text: string) => (printed += text));
    await new Promise((resolve) => child.once("close", resolve));
    expect(JSON.parse(printed)).toEqual([200, "http", "http", "http", "http", "http", "http"]);
    expect(requests).toBe(1);
    expect(proxies.map(({ tunnels }) => tunnels)).toEqual([[baseUrl.slice(8)], [baseUrl.slice(8)]]);
  });
});

describe("traceContext", () => {
  const TRACE: TraceContext = {
    traceparent: "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
    tracestate: "a=1",
  };

  it("calls the trace context callback in the caller's async context", async () => {
    let requests = 0;
    const baseUrl = await servePlain((_req, res) => {
      requests += 1;
      if (requests === 1) {
        res.writeHead(429, { "retry-after-ms": "1" }).end();
        return;
      }
      res.writeHead(200, { "content-type": "text/event-stream" });
      res.end(
        'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
      );
    });
    const requestId = new AsyncLocalStorage<string>();
    const seen: Array<string | undefined> = [];
    // The limiter admits each attempt from a timer that was started outside the call.
    const waiting: Array<() => void> = [];
    const ticker = setInterval(() => waiting.splice(0).forEach((admit) => admit()), 5);
    onTestFinished(() => clearInterval(ticker));
    const provider = build(baseUrl, {
      limiter: {
        acquire: () => new Promise((resolve) => waiting.push(() => resolve({ release: () => {} }))),
      },
      traceContext: () => {
        seen.push(requestId.getStore());
        return TRACE;
      },
    });
    await requestId.run("req-7", async () => {
      await collectStream(await provider.chat!.dispatchStream(REQUEST));
    });
    expect(requests).toBe(2);
    expect(seen).toEqual(["req-7", "req-7"]);
  });

  it("lets the trace context callback close the provider", async () => {
    let requests = 0;
    const baseUrl = await servePlain((req, res) => {
      requests += 1;
      answer(req, res);
    });
    const outcomes: AttemptOutcome[] = [];
    const provider: Provider = build(baseUrl, {
      limiter: { acquire: async () => ({ release: (outcome) => void outcomes.push(outcome) }) },
      traceContext: () => {
        provider.close();
        return TRACE;
      },
    });
    const error = await failure(() => provider.chat!.dispatch(REQUEST));
    // A closed provider sends nothing that was not sent (spec §1.7).
    expect(error.message).toBe("configuration error: provider has been closed");
    expect(requests).toBe(0);
    expect(outcomes.map((outcome) => outcome.error?.kind)).toEqual(["configuration"]);
  });

  it("sends nothing when the callback cancels the call", async () => {
    let requests = 0;
    const baseUrl = await servePlain((req, res) => {
      requests += 1;
      answer(req, res);
    });
    const cancel = new AbortController();
    const provider = build(baseUrl, {
      traceContext: () => {
        cancel.abort();
        return TRACE;
      },
    });
    expect((await failure(() => provider.chat!.dispatch(REQUEST, cancel.signal))).kind).toBe("cancelled");
    expect(requests).toBe(0);
  });

  it("takes a promise or another value for a failed trace context callback", async () => {
    const unhandled: unknown[] = [];
    const onUnhandled = (reason: unknown): void => void unhandled.push(reason);
    process.on("unhandledRejection", onUnhandled);
    onTestFinished(() => void process.off("unhandledRejection", onUnhandled));
    const headers: Array<readonly unknown[]> = [];
    const baseUrl = await servePlain((req, res) => {
      headers.push([req.headers["traceparent"], req.headers["tracestate"]]);
      answer(req, res);
    });
    const answers: Array<() => unknown> = [
      () => Promise.resolve(TRACE),
      () => Promise.reject(new Error("no span")),
      async () => {
        await sleep(1);
        throw new Error("no span");
      },
      () => ({ ...TRACE, then: (_ok: unknown, fail: (err: Error) => void) => fail(new Error("no span")) }),
      () => TRACE.traceparent,
      () => 7,
      () => [TRACE],
      () => ({ traceparent: [TRACE.traceparent] }),
      () => ({
        get traceparent(): string {
          throw new Error("no span");
        },
      }),
    ];
    for (const traceContext of answers) {
      const provider = build(baseUrl, { traceContext } as ClientOptions);
      await provider.chat!.dispatch(REQUEST);
    }
    await sleep(20);
    expect(headers).toEqual(answers.map(() => [undefined, undefined]));
    expect(unhandled).toEqual([]);
    // The same server does get the headers of a trace context.
    await build(baseUrl, { traceContext: () => TRACE }).chat!.dispatch(REQUEST);
    expect(headers.at(-1)).toEqual([TRACE.traceparent, TRACE.tracestate]);
  });
});
