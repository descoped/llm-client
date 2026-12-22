/** Punycode (RFC 3492), as far as a host's `xn--` labels need it (`spec/v0.3.md` §2.3). */

/** U+0080 to U+009F are controls: no host name holds one. */
const LAST_CONTROL = 0x9f;
/** Far above every offset a code point can have in a label, far below the end of the safe integers. */
const MAX_OFFSET = 2 ** 31 - 1;

/**
 * Whether a host's label is what it says it is: one that starts with `xn--` in any case holds the Punycode of code
 * points beyond ASCII, none of them a control. Any other label is as it is.
 */
export function isAsciiOrPunycode(label: string): boolean {
  return !/^xn--/i.test(label) || isPunycode(label.slice(4));
}

/** The decoder of RFC 3492 section 6.2, which checks each code point and keeps none. */
function isPunycode(encoded: string): boolean {
  const basicLength = Math.max(encoded.lastIndexOf("-"), 0);
  // A `-` with nothing before it separates nothing, and it is no digit.
  const digits = basicLength > 0 ? encoded.slice(basicLength + 1) : encoded;
  let length = basicLength;
  let codePoint = 0x80;
  let offset = 0;
  let bias = 72;
  let at = 0;
  if (digits === "") {
    return false;
  }
  while (at < digits.length) {
    const before = offset;
    let weight = 1;
    for (let k = 36; ; k += 36) {
      const digit = "abcdefghijklmnopqrstuvwxyz0123456789".indexOf(digits.charAt(at).toLowerCase() || " ");
      at += 1;
      offset += digit * weight;
      if (digit < 0 || offset > MAX_OFFSET) {
        return false;
      }
      const threshold = Math.min(Math.max(k - bias, 1), 26);
      if (digit < threshold) {
        break;
      }
      weight *= 36 - threshold;
    }
    length += 1;
    bias = adapt(offset - before, length, length === basicLength + 1);
    codePoint += Math.floor(offset / length);
    offset = (offset % length) + 1;
    if (codePoint <= LAST_CONTROL || codePoint > 0x10ffff || (codePoint >= 0xd800 && codePoint <= 0xdfff)) {
      return false;
    }
  }
  return true;
}

/** The bias of the next offset (RFC 3492 section 6.1). */
function adapt(offset: number, length: number, first: boolean): number {
  let delta = Math.floor(offset / (first ? 700 : 2));
  delta += Math.floor(delta / length);
  let k = 0;
  while (delta > 455) {
    delta = Math.floor(delta / 35);
    k += 36;
  }
  return k + Math.floor((36 * delta) / (delta + 38));
}
