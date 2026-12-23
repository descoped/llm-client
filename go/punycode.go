package llmclient

import (
	"math"
	"strings"
	"unicode/utf8"
)

// lastControl is the last of the controls U+0080 to U+009F: no host name holds one.
const lastControl = 0x9F

// isASCIIOrPunycode reports whether a host's label is what it says it is (spec §2.3): one that starts with xn-- in any
// case holds the Punycode (RFC 3492) of code points beyond ASCII, none of them a control. Any other label is as it is.
func isASCIIOrPunycode(label string) bool {
	return len(label) < 4 || !strings.EqualFold(label[:4], "xn--") || isPunycode(label[4:])
}

// isPunycode is the decoder of RFC 3492 section 6.2, which checks each code point and keeps none.
func isPunycode(encoded string) bool {
	// A - with nothing before it separates nothing, and it is no digit.
	basicLength, digits := 0, encoded
	if delimiter := strings.LastIndexByte(encoded, '-'); delimiter > 0 {
		basicLength, digits = delimiter, encoded[delimiter+1:]
	}
	if digits == "" {
		return false
	}
	length, codePoint, offset, bias := int64(basicLength), int64(0x80), int64(0), int64(72)
	for digits != "" {
		before, weight := offset, int64(1)
		for k := int64(36); ; k += 36 {
			if digits == "" {
				return false
			}
			digit, ok := punycodeDigit(digits[0])
			digits = digits[1:]
			offset += digit * weight
			// Far above every offset a code point can have in a label, far below an overflow.
			if !ok || offset > math.MaxInt32 {
				return false
			}
			threshold := min(max(k-bias, 1), 26)
			if digit < threshold {
				break
			}
			weight *= 36 - threshold
		}
		length++
		bias = punycodeBias(offset-before, length, length == int64(basicLength)+1)
		codePoint += offset / length
		offset = offset%length + 1
		if codePoint <= lastControl || codePoint > utf8.MaxRune || !utf8.ValidRune(rune(codePoint)) {
			return false
		}
	}
	return true
}

func punycodeDigit(b byte) (int64, bool) {
	switch {
	case b >= 'a' && b <= 'z':
		return int64(b - 'a'), true
	case b >= 'A' && b <= 'Z':
		return int64(b - 'A'), true
	case b >= '0' && b <= '9':
		return int64(b-'0') + 26, true
	}
	return 0, false
}

// punycodeBias is the bias of the next offset (RFC 3492 section 6.1).
func punycodeBias(delta, length int64, first bool) int64 {
	if first {
		delta /= 700
	} else {
		delta /= 2
	}
	delta += delta / length
	k := int64(0)
	for ; delta > 455; k += 36 {
		delta /= 35
	}
	return k + 36*delta/(delta+38)
}
