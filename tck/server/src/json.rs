use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    /// A number as its validated RFC 8259 lexeme: served exactly as a fixture writes it and
    /// compared exactly (`64` is not `64.0`).
    Number(String),
    String(String),
    Array(Vec<JsonValue>),
    Object(Object),
}

/// The entries of an object in the order they were written, so a body is served as a fixture writes it.
#[derive(Debug, Clone, Default)]
pub struct Object(Vec<(String, JsonValue)>);

impl Object {
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.0
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    }

    /// Adds an entry; the caller has checked that the key is new.
    pub fn insert(&mut self, key: String, value: JsonValue) {
        self.0.push((key, value));
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &JsonValue)> {
        self.0.iter().map(|(name, value)| (name, value))
    }
}

/// Two objects are equal whatever the order of their keys is.
impl PartialEq for Object {
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len()
            && self
                .iter()
                .all(|(name, value)| other.get(name) == Some(value))
    }
}

impl JsonValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            JsonValue::Number(n) => n.parse().ok(),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&Object> {
        match self {
            JsonValue::Object(m) => Some(m),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_object()?.get(key)
    }

    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_to(&mut out);
        out
    }

    fn write_to(&self, out: &mut String) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonValue::Number(n) => out.push_str(n),
            JsonValue::String(s) => write_escaped_string(s, out),
            JsonValue::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_to(out);
                }
                out.push(']');
            }
            JsonValue::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_string(k, out);
                    out.push(':');
                    v.write_to(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_escaped_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

#[derive(Debug)]
pub struct ParseError(pub String);

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

pub fn parse(input: &str) -> Result<JsonValue, ParseError> {
    let mut parser = Parser {
        src: input,
        bytes: input.as_bytes(),
        pos: 0,
    };
    parser.skip_ws();
    let val = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(ParseError(format!(
            "trailing bytes at offset {}",
            parser.pos
        )));
    }
    Ok(val)
}

/// The keys of the object at `path` in `input`, in the order written: `path` is dotted, as in
/// `questions.topic.criteria`, a numeric segment indexing an array, and empty for the root. `None` when there is
/// no object there.
pub fn keys_in_order(input: &str, path: &str) -> Result<Option<Vec<String>>, ParseError> {
    let segments: Vec<&str> = if path.is_empty() {
        Vec::new()
    } else {
        path.split('.').collect()
    };
    let mut parser = Parser {
        src: input,
        bytes: input.as_bytes(),
        pos: 0,
    };
    parser.keys_at(&segments)
}

/// Checks whether `actual` recursively satisfies every key/value in `expected`.
/// Objects match as subsets; arrays must match element-by-element (same length).
pub fn assert_contains(
    path: &str,
    expected: &JsonValue,
    actual: &JsonValue,
    errors: &mut Vec<String>,
) {
    match (expected, actual) {
        (JsonValue::Object(exp_map), JsonValue::Object(act_map)) => {
            for (k, exp_v) in exp_map.iter() {
                let child_path = format!("{path}/{k}");
                match act_map.get(k) {
                    Some(act_v) => assert_contains(&child_path, exp_v, act_v, errors),
                    None => errors.push(format!("missing expected key {child_path}")),
                }
            }
        }
        (JsonValue::Array(exp_arr), JsonValue::Array(act_arr)) => {
            if exp_arr.len() != act_arr.len() {
                errors.push(format!(
                    "array length mismatch at {path}: expected {}, got {}",
                    exp_arr.len(),
                    act_arr.len()
                ));
                return;
            }
            for (i, (e, a)) in exp_arr.iter().zip(act_arr.iter()).enumerate() {
                assert_contains(&format!("{path}/{i}"), e, a, errors);
            }
        }
        (JsonValue::Number(e), JsonValue::Number(a)) => {
            if !numbers_equal(e, a) {
                errors.push(format!("number mismatch at {path}: expected {e}, got {a}"));
            }
        }
        _ => {
            if expected != actual {
                errors.push(format!(
                    "value mismatch at {path}: expected {}, got {}",
                    expected.to_json_string(),
                    actual.to_json_string()
                ));
            }
        }
    }
}

/// Two number lexemes are equal when both are integers of the same value, or both have a
/// fraction or exponent and parse to the same double. An integer never equals a non-integer
/// lexeme (`64` against `64.0` or `6.4e1`): a client that serializes an integer field as a
/// double is caught.
fn numbers_equal(expected: &str, actual: &str) -> bool {
    let is_integer = |s: &str| !s.contains(['.', 'e', 'E']);
    match (is_integer(expected), is_integer(actual)) {
        (true, true) => canonical_integer(expected) == canonical_integer(actual),
        (false, false) => expected.parse::<f64>().ok() == actual.parse::<f64>().ok(),
        _ => false,
    }
}

/// An integer lexeme without its sign on zero (`-0` is `0`); the grammar already refuses
/// leading zeros, so the digits are canonical.
fn canonical_integer(s: &str) -> &str {
    if s == "-0" { "0" } else { s }
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, ParseError> {
        self.skip_ws();
        match self.peek() {
            Some(b'n') => self.parse_literal(b"null", JsonValue::Null),
            Some(b't') => self.parse_literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", JsonValue::Bool(false)),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(other) => Err(ParseError(format!(
                "unexpected byte '{}' at offset {}",
                other as char, self.pos
            ))),
            None => Err(ParseError("unexpected EOF".into())),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, ParseError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(ParseError(format!(
                "invalid literal at offset {}",
                self.pos
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String, ParseError> {
        if self.next() != Some(b'"') {
            return Err(ParseError("expected '\"'".into()));
        }
        let mut out = String::new();
        while let Some(b) = self.next() {
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self
                        .next()
                        .ok_or_else(|| ParseError("unterminated escape".into()))?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.next() != Some(b'\\') || self.next() != Some(b'u') {
                                    return Err(ParseError("missing low surrogate".into()));
                                }
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(ParseError("invalid low surrogate".into()));
                                }
                                let cp = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                let ch = char::from_u32(cp)
                                    .ok_or_else(|| ParseError("invalid surrogate pair".into()))?;
                                out.push(ch);
                            } else {
                                let ch = char::from_u32(code as u32)
                                    .ok_or_else(|| ParseError("invalid unicode scalar".into()))?;
                                out.push(ch);
                            }
                        }
                        _ => return Err(ParseError(format!("invalid escape \\{}", esc as char))),
                    }
                }
                c if c < 0x20 => {
                    return Err(ParseError(format!(
                        "unescaped control byte 0x{c:02x} in string"
                    )));
                }
                _ => {
                    // The input is a `str` and the parser only stops on character boundaries, so
                    // the character starting at `self.pos - 1` decodes from there alone.
                    let start = self.pos - 1;
                    let ch = self.src[start..]
                        .chars()
                        .next()
                        .ok_or_else(|| ParseError("EOF".into()))?;
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        Err(ParseError("unterminated string".into()))
    }

    fn parse_hex4(&mut self) -> Result<u16, ParseError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(ParseError("truncated \\u escape".into()));
        }
        let digits = &self.bytes[self.pos..self.pos + 4];
        // `from_str_radix` alone would take a leading `+` (`\u+041`).
        if !digits.iter().all(u8::is_ascii_hexdigit) {
            return Err(ParseError(format!(
                "invalid \\u escape at offset {}",
                self.pos
            )));
        }
        let slice =
            std::str::from_utf8(digits).map_err(|_| ParseError("invalid \\u hex".into()))?;
        self.pos += 4;
        u16::from_str_radix(slice, 16).map_err(|_| ParseError(format!("invalid hex {slice}")))
    }

    /// The RFC 8259 number grammar: `-? (0 | [1-9][0-9]*) (. [0-9]+)? ([eE] [+-]? [0-9]+)?`.
    /// `064`, `64.`, `.5` and `1e` are refused.
    fn parse_number(&mut self) -> Result<JsonValue, ParseError> {
        let start = self.pos;
        let invalid = |p: &Self| ParseError(format!("invalid number at offset {start}..{}", p.pos));
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    return Err(invalid(self));
                }
            }
            Some(b'1'..=b'9') => self.skip_digits(),
            _ => return Err(invalid(self)),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err(invalid(self));
            }
            self.skip_digits();
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err(invalid(self));
            }
            self.skip_digits();
        }
        let s = &self.src[start..self.pos];
        if !s.parse::<f64>().is_ok_and(f64::is_finite) {
            return Err(ParseError(format!("non-finite number '{s}'")));
        }
        Ok(JsonValue::Number(s.to_string()))
    }

    fn skip_digits(&mut self) {
        while self.peek().is_some_and(|b| b.is_ascii_digit()) {
            self.pos += 1;
        }
    }

    /// The keys of the object at `path` below the value that starts here, in the order written.
    fn keys_at(&mut self, path: &[&str]) -> Result<Option<Vec<String>>, ParseError> {
        self.skip_ws();
        let (first, rest) = match (path.split_first(), self.peek()) {
            (None, Some(b'{')) => return self.object_keys().map(Some),
            (Some(split), Some(b'{' | b'[')) => split,
            _ => return self.parse_value().map(|_| None),
        };
        let open = self.next();
        let close = if open == Some(b'{') { b'}' } else { b']' };
        let mut found = None;
        let mut index = 0usize;
        self.skip_ws();
        if self.peek() == Some(close) {
            self.next();
            return Ok(None);
        }
        loop {
            self.skip_ws();
            let here = if close == b'}' {
                let key = self.parse_string()?;
                self.skip_ws();
                if self.next() != Some(b':') {
                    return Err(ParseError("expected ':' after object key".into()));
                }
                key == *first
            } else {
                index += 1;
                first.parse::<usize>().ok() == Some(index - 1)
            };
            if here {
                found = self.keys_at(rest)?;
            } else {
                self.parse_value()?;
            }
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(c) if c == close => return Ok(found),
                _ => {
                    return Err(ParseError(
                        "expected ',' or the end of an object or array".into(),
                    ));
                }
            }
        }
    }

    /// The keys of the object that starts here, in the order written.
    fn object_keys(&mut self) -> Result<Vec<String>, ParseError> {
        self.next(); // '{'
        let mut keys = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.next();
            return Ok(keys);
        }
        loop {
            self.skip_ws();
            keys.push(self.parse_string()?);
            self.skip_ws();
            if self.next() != Some(b':') {
                return Err(ParseError("expected ':' after object key".into()));
            }
            self.parse_value()?;
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b'}') => return Ok(keys),
                _ => return Err(ParseError("expected ',' or '}' in object".into())),
            }
        }
    }

    fn parse_array(&mut self) -> Result<JsonValue, ParseError> {
        self.next(); // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.next();
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b']') => return Ok(JsonValue::Array(items)),
                _ => return Err(ParseError("expected ',' or ']' in array".into())),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, ParseError> {
        self.next(); // '{'
        let mut map = Object::default();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.next();
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next() != Some(b':') {
                return Err(ParseError("expected ':' after object key".into()));
            }
            let val = self.parse_value()?;
            if map.get(&key).is_some() {
                return Err(ParseError(format!("duplicate object key {key:?}")));
            }
            map.insert(key, val);
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b'}') => return Ok(JsonValue::Object(map)),
                _ => return Err(ParseError("expected ',' or '}' in object".into())),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_nested_json_and_escapes() {
        let raw = r#"{"b":[1,true,null,"hi\n\"there\""],"a":{"d":0.25,"c":1}}"#;
        let parsed = parse(raw).expect("valid json");
        assert_eq!(parsed.to_json_string(), raw);
        let reordered = r#"{"a":{"c":1,"d":0.25},"b":[1,true,null,"hi\n\"there\""]}"#;
        assert_eq!(parse(reordered).expect("valid json"), parsed);
    }

    #[test]
    fn refuses_input_outside_the_rfc_8259_grammar() {
        for bad in [
            "064",
            "-064",
            "64.",
            ".5",
            "1e",
            "1e+",
            "-",
            "+1",
            "01.5",
            r#""\u+041""#,
            r#""\u00g1""#,
            r#"{"a":1,"a":2}"#,
            "1e400",
        ] {
            assert!(parse(bad).is_err(), "{bad} should be refused");
        }
        for good in [
            "0",
            "-0",
            "64",
            "6.4e1",
            "0.5",
            "1E-3",
            r#""\u0041""#,
            r#"{"a":1,"b":2}"#,
        ] {
            assert!(parse(good).is_ok(), "{good} should parse");
        }
    }

    #[test]
    fn numbers_compare_exactly_and_serve_as_written() {
        let num = |s: &str| parse(s).unwrap();
        let mismatches = |e: &str, a: &str| {
            let mut errs = Vec::new();
            assert_contains("", &num(e), &num(a), &mut errs);
            errs.len()
        };
        assert_eq!(mismatches("64", "64"), 0);
        assert_eq!(mismatches("0", "-0"), 0);
        assert_eq!(mismatches("0.5", "5e-1"), 0);
        assert_eq!(mismatches("64", "64.0"), 1);
        assert_eq!(mismatches("64", "6.4e1"), 1);
        // Equal as doubles, different as integers.
        assert_eq!(mismatches("9007199254740993", "9007199254740992"), 1);
        assert_eq!(
            num("18446744073709551616").to_json_string(),
            "18446744073709551616"
        );
        assert_eq!(
            num("9007199254740993").as_u64(),
            Some(9_007_199_254_740_993)
        );
    }

    #[test]
    fn keys_in_order_reads_the_order_written_at_a_path() {
        let body = r#"{"model":"m","questions":{"b":{"criteria":{"z":null,"a":"x"}},"a":{}},"list":[{"y":1,"x":2}]}"#;
        assert_eq!(
            keys_in_order(body, "questions").unwrap(),
            Some(vec!["b".to_string(), "a".to_string()])
        );
        assert_eq!(
            keys_in_order(body, "questions.b.criteria").unwrap(),
            Some(vec!["z".to_string(), "a".to_string()])
        );
        assert_eq!(
            keys_in_order(body, "list.0").unwrap(),
            Some(vec!["y".to_string(), "x".to_string()])
        );
        assert_eq!(
            keys_in_order(body, "").unwrap(),
            Some(vec![
                "model".to_string(),
                "questions".to_string(),
                "list".to_string()
            ])
        );
        assert_eq!(keys_in_order(body, "model").unwrap(), None);
        assert_eq!(keys_in_order(body, "questions.c").unwrap(), None);
        assert_eq!(keys_in_order(body, "list.1").unwrap(), None);
    }

    #[test]
    fn decodes_multibyte_strings() {
        let raw = r#"{"k":"æøå 東京 😀"}"#;
        assert_eq!(
            parse(raw).unwrap().get("k").and_then(JsonValue::as_str),
            Some("æøå 東京 😀")
        );
    }

    #[test]
    fn assert_contains_matches_object_subset_and_flags_mismatch() {
        let exp = parse(r#"{"model":"gpt-6.2-sol","reasoning":{"effort":"low"}}"#).unwrap();
        let act = parse(
            r#"{"model":"gpt-6.2-sol","store":false,"reasoning":{"effort":"low","extra":1}}"#,
        )
        .unwrap();
        let mut errs = Vec::new();
        assert_contains("", &exp, &act, &mut errs);
        assert!(errs.is_empty(), "{errs:?}");

        let bad = parse(r#"{"model":"other"}"#).unwrap();
        assert_contains("", &exp, &bad, &mut errs);
        assert_eq!(errs.len(), 2);
    }
}
