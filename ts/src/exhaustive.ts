/**
 * Compile-time exhaustiveness guard for closed sum types.
 * Every closed union switch must terminate with `assertNever(value)`.
 */
export function assertNever(value: never, context = "unhandled variant"): never {
  throw new Error(`${context}: ${String(value)}`);
}

/**
 * Every value of a closed string union, in the order given. The record needs a key for each value
 * and takes no other, so a list that misses one does not compile.
 */
export function allOf<T extends string>(names: Readonly<Record<T, true>>): readonly T[] {
  return Object.keys(names) as T[];
}
