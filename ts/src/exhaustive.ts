/**
 * Compile-time exhaustiveness guard for closed sum types.
 * Every closed union switch must terminate with `assertNever(value)`.
 */
export function assertNever(value: never, context = "unhandled variant"): never {
  throw new Error(`${context}: ${String(value)}`);
}
