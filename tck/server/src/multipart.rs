//! Reads a `multipart/form-data` request the strict way (RFC 7578, RFC 2046 §5.1.1), so that a client whose
//! framing a vendor may refuse fails here first.

use crate::json::JsonValue;

/// One part, in the form a scenario states it: `value` for a text, the rest for a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Part {
    Text {
        name: String,
        value: String,
    },
    File {
        name: String,
        filename: String,
        content_type: String,
        base64: String,
    },
}

/// The `multipart` list of a scenario's `expect_request`.
pub fn parse_expected(list: &JsonValue) -> Result<Vec<Part>, String> {
    let parts = list.as_array().ok_or("multipart must be an array")?;
    parts
        .iter()
        .map(|part| {
            let field = |key: &str| {
                part.get(key)
                    .and_then(JsonValue::as_str)
                    .map(str::to_string)
                    .ok_or_else(|| format!("multipart part missing {key}"))
            };
            let name = field("name")?;
            if part.get("value").is_some() {
                return Ok(Part::Text {
                    name,
                    value: field("value")?,
                });
            }
            Ok(Part::File {
                name,
                filename: field("filename")?,
                content_type: field("content_type")?,
                base64: field("base64")?,
            })
        })
        .collect()
}

/// The parts of a request body, or what is wrong with its framing.
pub fn read(content_type: &str, body: &[u8]) -> Result<Vec<Part>, String> {
    let boundary = content_type
        .strip_prefix("multipart/form-data; boundary=")
        .ok_or_else(|| format!("content-type is '{content_type}'"))?;
    if !(22..=70).contains(&boundary.len()) || !boundary.bytes().all(|b| b.is_ascii_alphanumeric())
    {
        return Err(format!(
            "the boundary '{boundary}' is not 22 to 70 letters and digits"
        ));
    }
    let delimiter = format!("\r\n--{boundary}");
    let mut rest = body
        .strip_prefix(&delimiter.as_bytes()[2..])
        .ok_or("the body does not begin with the boundary")?;
    let mut parts = Vec::new();
    loop {
        if rest == b"--" || rest == b"--\r\n" {
            return Ok(parts);
        }
        let part = rest
            .strip_prefix(b"\r\n")
            .ok_or("a boundary line does not end in CRLF")?;
        let end = find(part, delimiter.as_bytes()).ok_or("a part has no boundary after it")?;
        parts.push(read_part(&part[..end])?);
        rest = &part[end + delimiter.len()..];
    }
}

fn read_part(part: &[u8]) -> Result<Part, String> {
    let head_end = find(part, b"\r\n\r\n").ok_or("a part has no empty line after its headers")?;
    let head = std::str::from_utf8(&part[..head_end]).map_err(|_| "part headers are not UTF-8")?;
    let content = &part[head_end + 4..];
    let (mut disposition, mut content_type) = (None, None);
    for line in head.split("\r\n") {
        let (name, value) = line
            .split_once(": ")
            .ok_or_else(|| format!("malformed part header '{line}'"))?;
        let slot = match name.to_ascii_lowercase().as_str() {
            "content-disposition" => &mut disposition,
            "content-type" => &mut content_type,
            _ => return Err(format!("a part has the header '{name}'")),
        };
        if slot.replace(value).is_some() {
            return Err(format!("a part has the header '{name}' twice"));
        }
    }
    let disposition = disposition.ok_or("a part has no Content-Disposition")?;
    let quoted = disposition
        .strip_prefix("form-data; name=\"")
        .and_then(|d| d.strip_suffix('"'))
        .ok_or_else(|| format!("malformed Content-Disposition '{disposition}'"))?;
    match (quoted.split_once("\"; filename=\""), content_type) {
        (None, None) => Ok(Part::Text {
            name: quoted.to_string(),
            value: String::from_utf8(content.to_vec()).map_err(|_| "a text part is not UTF-8")?,
        }),
        (Some((name, filename)), Some(content_type)) => Ok(Part::File {
            name: name.to_string(),
            filename: filename.to_string(),
            content_type: content_type.to_string(),
            base64: to_base64(content),
        }),
        (None, Some(_)) => Err("a text part has a Content-Type".into()),
        (Some(_), None) => Err("a file part has no Content-Type".into()),
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// RFC 4648 §4, with padding.
fn to_base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let group = chunk
            .iter()
            .enumerate()
            .fold(0u32, |acc, (i, b)| acc | u32::from(*b) << (16 - 8 * i));
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(ALPHABET[(group >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// RFC 4648 §4 with padding, the inverse of `to_base64`: `None` for any other text, unused bits that are not zero
/// included (§3.5), so that a fixture means one body only.
pub fn decode_base64(text: &str) -> Option<Vec<u8>> {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if !text.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let quads: Vec<&[u8]> = text.as_bytes().chunks(4).collect();
    for (index, quad) in quads.iter().enumerate() {
        let padding = quad.iter().rev().take_while(|b| **b == b'=').count();
        if padding > 2 || (padding > 0 && index + 1 != quads.len()) {
            return None;
        }
        let mut group = 0u32;
        for (i, b) in quad[..4 - padding].iter().enumerate() {
            let value = ALPHABET.iter().position(|a| a == b)?;
            group |= u32::try_from(value).ok()? << (18 - 6 * i);
        }
        let bytes = group.to_be_bytes();
        let kept = 3 - padding;
        if bytes[1 + kept..].iter().any(|b| *b != 0) {
            return None;
        }
        out.extend_from_slice(&bytes[1..=kept]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const B: &str = "abcdefghijklmnopqrstuv0123456789";

    fn body(parts: &str) -> Vec<u8> {
        parts.replace('B', B).into_bytes()
    }

    fn header() -> String {
        format!("multipart/form-data; boundary={B}")
    }

    #[test]
    fn reads_text_and_file_parts() {
        let mut bytes = body(
            "--B\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nm\n\"1\"\r\n--B\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
        );
        bytes.extend_from_slice(b"\xff\r\n--\0\r\n");
        bytes.extend_from_slice(&body("\r\n--B--\r\n"));
        assert_eq!(
            read(&header(), &bytes).unwrap(),
            vec![
                Part::Text {
                    name: "model".into(),
                    value: "m\n\"1\"".into()
                },
                Part::File {
                    name: "file".into(),
                    filename: "audio.wav".into(),
                    content_type: "audio/wav".into(),
                    base64: "/w0KLS0ADQo=".into()
                },
            ]
        );
    }

    #[test]
    fn refuses_loose_framing() {
        let part = "Content-Disposition: form-data; name=\"a\"";
        for (why, text) in [
            ("LF", format!("--B\n{part}\n\nx\n--B--\n")),
            ("no end", format!("--B\r\n{part}\r\n\r\nx\r\n--B\r\n")),
            (
                "preamble",
                format!("\r\n--B\r\n{part}\r\n\r\nx\r\n--B--\r\n"),
            ),
            (
                "another header",
                format!("--B\r\n{part}\r\nContent-Length: 1\r\n\r\nx\r\n--B--\r\n"),
            ),
            (
                "a type on a text",
                format!("--B\r\n{part}\r\nContent-Type: text/plain\r\n\r\nx\r\n--B--\r\n"),
            ),
            (
                "no type on a file",
                format!("--B\r\n{part}; filename=\"f\"\r\n\r\nx\r\n--B--\r\n"),
            ),
        ] {
            assert!(read(&header(), &body(&text)).is_err(), "{why}");
        }
        let good = body(&format!("--B\r\n{part}\r\n\r\nx\r\n--B--\r\n"));
        assert!(read(&header(), &good).is_ok());
        assert!(read("multipart/form-data", &good).is_err());
        assert!(read("multipart/form-data; boundary=short", &good).is_err());
    }

    #[test]
    fn base64_pads() {
        for (bytes, text) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(to_base64(bytes.as_bytes()), text);
            assert_eq!(decode_base64(text).as_deref(), Some(bytes.as_bytes()));
        }
    }

    #[test]
    fn base64_decodes_only_its_own_form() {
        for text in ["Zg", "Zh==", "Zg=a", "Zg==Zg==", "Z===", "Zm9v!mFy"] {
            assert_eq!(decode_base64(text), None, "{text}");
        }
        assert_eq!(decode_base64("/w0K").as_deref(), Some(&b"\xff\r\n"[..]));
    }
}
