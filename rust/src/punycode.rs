//! Punycode (RFC 3492), as far as a host's `xn--` labels need it (`spec/v0.1.md` §2.3).

/// The last code point below the first one a host name can hold beyond ASCII: U+0080 to U+009F are controls.
const LAST_CONTROL: u32 = 0x9F;
/// Far above every offset a code point can have in a label, far below an overflow of `u64`.
const MAX_OFFSET: u64 = i32::MAX as u64;

/// Whether a host's label is what it says it is: one that starts with `xn--` in any case holds the
/// Punycode of code points beyond ASCII, none of them a control. Any other label is as it is.
pub(crate) fn is_ascii_or_punycode(label: &str) -> bool {
    match label.split_at_checked(4) {
        Some((prefix, encoded)) if prefix.eq_ignore_ascii_case("xn--") => is_punycode(encoded),
        _ => true,
    }
}

/// The decoder of RFC 3492 section 6.2, which checks each code point and keeps none.
fn is_punycode(encoded: &str) -> bool {
    // A `-` with nothing before it separates nothing, and it is no digit.
    let (basic, digits) = encoded
        .rsplit_once('-')
        .filter(|(basic, _)| !basic.is_empty())
        .unwrap_or(("", encoded));
    let mut length = basic.len() as u64;
    let (mut code_point, mut offset, mut bias) = (0x80, 0, 72);
    let mut digits = digits.bytes().peekable();
    if digits.peek().is_none() {
        return false;
    }
    while digits.peek().is_some() {
        let before = offset;
        let (mut weight, mut k) = (1, 36);
        loop {
            let Some(digit) = digits.next().and_then(digit) else {
                return false;
            };
            offset += digit * weight;
            if offset > MAX_OFFSET {
                return false;
            }
            let threshold = k.clamp(bias + 1, bias + 26) - bias;
            if digit < threshold {
                break;
            }
            weight *= 36 - threshold;
            k += 36;
        }
        length += 1;
        bias = adapt(offset - before, length, length == basic.len() as u64 + 1);
        code_point += offset / length;
        offset = offset % length + 1;
        let scalar = u32::try_from(code_point).ok().and_then(char::from_u32);
        if scalar.is_none_or(|c| u32::from(c) <= LAST_CONTROL) {
            return false;
        }
    }
    true
}

fn digit(b: u8) -> Option<u64> {
    match b {
        b'a'..=b'z' => Some(u64::from(b - b'a')),
        b'A'..=b'Z' => Some(u64::from(b - b'A')),
        b'0'..=b'9' => Some(u64::from(b - b'0') + 26),
        _ => None,
    }
}

/// The bias of the next offset (RFC 3492 section 6.1).
fn adapt(delta: u64, length: u64, first: bool) -> u64 {
    let mut delta = if first { delta / 700 } else { delta / 2 };
    delta += delta / length;
    let mut k = 0;
    while delta > 455 {
        delta /= 35;
        k += 36;
    }
    k + 36 * delta / (delta + 38)
}
