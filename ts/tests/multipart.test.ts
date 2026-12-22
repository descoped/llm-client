import { expect, it } from "vitest";
import { formCallBody } from "../src/adapters/call_body.js";

// At least 128 random bits in letters and digits, new for every form (spec §7.3).
it("gives every form a random boundary", () => {
  const boundary = () => formCallBody([["model", "m"]], [], {}).contentType.split("boundary=")[1]!;
  const one = boundary();
  expect(one).toMatch(/^[0-9A-Za-z]{32,}$/);
  expect(boundary()).not.toBe(one);
});
