//! The `multipart/form-data` body (RFC 7578) of a call that uploads files (`spec/v0.3.md` §7.3, §7.4).

use crate::adapters::provider_options::option_parts;
use crate::error::LlmProviderError;
use serde_json::{Map, Value};
use uuid::Uuid;

/// The body of a call that uploads a file only sometimes.
pub(crate) enum Body {
    Json(Value),
    Form(Multipart),
}

pub(crate) struct Multipart {
    pub content_type: String,
    pub body: Vec<u8>,
}

pub(crate) struct FilePart<'a> {
    pub name: &'static str,
    pub filename: String,
    pub media_type: &'a str,
    pub bytes: &'a [u8],
}

/// The text parts, then the provider options, then the files.
pub(crate) fn form(
    fields: &[(&str, &str)],
    options: &Map<String, Value>,
    files: &[FilePart<'_>],
) -> Result<Multipart, LlmProviderError> {
    let names = fields.iter().map(|(name, _)| *name);
    let taken: Vec<&str> = names.chain(files.iter().map(|file| file.name)).collect();
    let options = option_parts(options, &taken)?;
    let options = options.iter().map(|(name, value)| (*name, value.as_str()));

    // A version 4 UUID has 122 random bits, and the spec asks for 128.
    let boundary = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
    let size: usize = files.iter().map(|file| file.bytes.len() + 256).sum();
    let mut body = Vec::with_capacity(size + 1024);
    for (name, value) in fields.iter().copied().chain(options) {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    for file in files {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{}\"; filename=\"{}\"\r\nContent-Type: {}\r\n\r\n",
                file.name, file.filename, file.media_type
            )
            .as_bytes(),
        );
        body.extend_from_slice(file.bytes);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    Ok(Multipart {
        content_type: format!("multipart/form-data; boundary={boundary}"),
        body,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// At least 128 random bits in letters and digits, new for every form (spec §7.3).
    #[test]
    fn every_form_has_a_random_boundary() {
        let boundary = || {
            let form = form(&[("model", "m")], &Map::new(), &[]).unwrap();
            let prefix = "multipart/form-data; boundary=";
            form.content_type.strip_prefix(prefix).unwrap().to_owned()
        };
        let (one, two) = (boundary(), boundary());
        assert_ne!(one, two);
        assert!(one.len() >= 32 && one.bytes().all(|b| b.is_ascii_alphanumeric()));
    }
}
