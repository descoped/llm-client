import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { describe, expect, it } from "vitest";
import { LlmClientError, openaiCompatible, type EmbeddingRequest } from "../src/index.js";

// The embedder decodes the caller's request before any HTTP call (spec §7.2): a JavaScript caller, or a request
// held in a variable, gets past the types, so an unknown key or a missing `inputs` must fail as configuration and
// never reach the server.
describe("embed decodes the caller's request", () => {
  async function withServer(fn: (baseUrl: string, bodies: string[]) => Promise<void>): Promise<void> {
    const bodies: string[] = [];
    const server = createServer((req: IncomingMessage, res: ServerResponse) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        bodies.push(Buffer.concat(chunks).toString("utf8"));
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            data: [{ index: 0, embedding: [0.25, 0.5, 0.75] }],
            usage: { prompt_tokens: 1 },
          }),
        );
      });
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
    const { port } = server.address() as AddressInfo;
    try {
      await fn(`http://127.0.0.1:${port}`, bodies);
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  }

  it("refuses an unknown key and a missing inputs as configuration, with no request sent", async () => {
    await withServer(async (baseUrl, bodies) => {
      using provider = openaiCompatible(baseUrl);
      const malformed = [
        { model: "m", inputs: ["a"], dimension: 2 },
        { model: "m", input: ["a"] },
      ] as unknown as EmbeddingRequest[];
      for (const request of malformed) {
        let caught: unknown;
        try {
          await provider.embedder!.embed(request);
        } catch (err) {
          caught = err;
        }
        expect(caught).toBeInstanceOf(LlmClientError);
        expect((caught as LlmClientError).kind).toBe("configuration");
      }
      expect(bodies).toEqual([]);
    });
  });

  it("still sends a valid request", async () => {
    await withServer(async (baseUrl, bodies) => {
      using provider = openaiCompatible(baseUrl);
      const response = await provider.embedder!.embed({ model: "m", inputs: ["a"] });
      expect(Array.from(response.embeddings[0]!)).toEqual([0.25, 0.5, 0.75]);
      expect(response.usage).toEqual({ input_tokens: 1 });
      expect(bodies).toHaveLength(1);
      expect(JSON.parse(bodies[0]!)).toMatchObject({ model: "m", input: ["a"] });
    });
  });
});
