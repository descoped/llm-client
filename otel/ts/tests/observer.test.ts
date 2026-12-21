// The observer on a real provider with the OpenTelemetry SDK: what the events alone do not show.

import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import {
  collectStream,
  createRequest,
  openaiCompatible,
  responseText,
  userMessage,
  type LlmObserver,
} from "@descoped/llm-client";
import { context, trace } from "@opentelemetry/api";
import { AsyncLocalStorageContextManager } from "@opentelemetry/context-async-hooks";
import {
  AggregationTemporality,
  InMemoryMetricExporter,
  MeterProvider,
  PeriodicExportingMetricReader,
  type Histogram,
} from "@opentelemetry/sdk-metrics";
import {
  TracerProvider,
  InMemorySpanExporter,
  SimpleSpanProcessor,
} from "@opentelemetry/sdk-trace";
import { afterEach, expect, it } from "vitest";
import { OpenTelemetryObserver } from "../src/index.js";

async function streamAfterA429(observer: LlmObserver): Promise<string> {
  let requests = 0;
  const server = createServer((req, res) => {
    req.resume();
    if (++requests === 1) {
      res.writeHead(429, { "retry-after-ms": "20" }).end();
      return;
    }
    res.writeHead(200, { "content-type": "text/event-stream" });
    res.end(
      'data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}],' +
        '"usage":{"prompt_tokens":7,"completion_tokens":3}}\n\ndata: [DONE]\n\n',
    );
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  try {
    const { port } = server.address() as AddressInfo;
    using provider = openaiCompatible(`http://127.0.0.1:${port}`, undefined, { observer });
    const request = createRequest({
      model: "m",
      messages: [userMessage("a secret prompt")],
      max_tokens: 16,
    });
    return responseText(await collectStream(await provider.chat!.dispatchStream(request)));
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
}

afterEach(() => context.disable());

it("makes a span under the caller's that covers the retry", async () => {
  context.setGlobalContextManager(new AsyncLocalStorageContextManager().enable());
  const spanExporter = new InMemorySpanExporter();
  const tracerProvider = new TracerProvider({
    spanProcessors: [new SimpleSpanProcessor({ exporter: spanExporter })],
  });
  const metricExporter = new InMemoryMetricExporter(AggregationTemporality.CUMULATIVE);
  const reader = new PeriodicExportingMetricReader({ exporter: metricExporter });
  const observer = new OpenTelemetryObserver({
    tracerProvider,
    meterProvider: new MeterProvider({ readers: [reader] }),
  });

  const parent = tracerProvider.getTracer("app").startSpan("handle request");
  const text = await context.with(trace.setSpan(context.active(), parent), () =>
    streamAfterA429(observer),
  );
  parent.end();
  expect(text).toBe("hi");

  const [call, ...rest] = spanExporter.getFinishedSpans();
  expect(rest).toHaveLength(1);
  expect(call!.parentSpanContext?.spanId).toBe(parent.spanContext().spanId);
  expect(call!.duration[0] + call!.duration[1] / 1e9).toBeGreaterThanOrEqual(0.02);
  expect(call!.instrumentationScope.name).toBe("@descoped/llm-client-otel");
  expect(JSON.stringify([call!.name, call!.attributes, call!.events])).not.toContain("secret");

  await reader.forceFlush();
  const metrics = new Map(
    metricExporter
      .getMetrics()
      .flatMap((r) => r.scopeMetrics)
      .flatMap((s) => s.metrics)
      .map((m) => [m.descriptor.name, m.dataPoints]),
  );
  await reader.shutdown();
  const attempts = metrics.get("io.descoped.llm_client.attempt.duration")!;
  expect(attempts.map((p) => p.attributes["http.response.status_code"])).toEqual([429, 200]);
  expect((attempts[0]!.value as Histogram).buckets.boundaries.at(-1)).toBe(600);
  const duration = metrics.get("gen_ai.client.inference.duration")!;
  expect((duration[0]!.value as Histogram).buckets.boundaries.at(-1)).toBe(60);
  expect(metrics.get("gen_ai.client.inference.usage.input_tokens")![0]!.value).toBe(7);
});

it("leaves the call untouched without an SDK", async () => {
  expect(await streamAfterA429(new OpenTelemetryObserver())).toBe("hi");
});
