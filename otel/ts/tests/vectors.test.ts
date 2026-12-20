// Runs `otel/vectors.json`: observer events in, spans and measurements out.

import { readFileSync } from "node:fs";
import type { AttemptEndEvent, CallEndEvent } from "@descoped/llm-client";
import { SpanKind, SpanStatusCode, type MeterProvider } from "@opentelemetry/api";
import {
  TracerProvider,
  InMemorySpanExporter,
  SimpleSpanProcessor,
} from "@opentelemetry/sdk-trace";
import { describe, expect, it } from "vitest";
import { OpenTelemetryObserver } from "../src/index.js";
import { VERSION } from "../src/observer.js";

interface Case {
  readonly id: string;
  readonly provider_names?: Record<string, string>;
  readonly events: ({ attempt_end: AttemptEndEvent } | { call_end: CallEndEvent })[];
  readonly expected: { readonly spans: unknown[]; readonly measurements: unknown[] };
}

const { cases } = JSON.parse(
  readFileSync(new URL("../../vectors.json", import.meta.url), "utf8"),
) as { cases: Case[] };

/** Keeps every single measurement, in order, where the SDK would add them up. */
function recordingMeterProvider(log: unknown[]): MeterProvider {
  const instrument = (kind: string) => (name: string, options: { unit: string }) => {
    const record = (value: number, attributes: object): void => {
      log.push({ name, instrument: kind, unit: options.unit, value, attributes });
    };
    return { record, add: record };
  };
  const meter = { createCounter: instrument("counter"), createHistogram: instrument("histogram") };
  return { getMeter: () => meter } as unknown as MeterProvider;
}

describe("vectors", () => {
  it.each(cases)("$id", (c) => {
    const exporter = new InMemorySpanExporter();
    const measurements: unknown[] = [];
    const observer = new OpenTelemetryObserver({
      tracerProvider: new TracerProvider({
        spanProcessors: [new SimpleSpanProcessor({ exporter: exporter })],
      }),
      meterProvider: recordingMeterProvider(measurements),
      ...(c.provider_names !== undefined ? { providerNames: c.provider_names } : {}),
    });
    for (const event of c.events) {
      if ("attempt_end" in event) {
        observer.onAttemptEnd(event.attempt_end);
      } else {
        observer.onCallEnd(event.call_end);
      }
    }
    const spans = exporter.getFinishedSpans().map((span) => ({
      name: span.name,
      kind: SpanKind[span.kind]?.toLowerCase(),
      status: SpanStatusCode[span.status.code]?.toLowerCase(),
      duration_seconds: span.duration[0] + span.duration[1] / 1e9,
      attributes: span.attributes,
    }));
    expect(spans).toStrictEqual(c.expected.spans);
    expect(measurements).toStrictEqual(c.expected.measurements);
  });
});

it("reports the version of the package", () => {
  const { version } = JSON.parse(
    readFileSync(new URL("../package.json", import.meta.url), "utf8"),
  ) as { version: string };
  expect(VERSION).toBe(version);
});
