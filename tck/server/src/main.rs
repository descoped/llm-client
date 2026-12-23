mod json;
mod multipart;
mod tls;

use json::{JsonValue, Object, assert_contains};
use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;
use tls::TlsMode;

#[derive(Debug, Clone)]
struct ExpectRequest {
    method: String,
    path: String,
    query: BTreeMap<String, String>,
    required_headers: BTreeMap<String, String>,
    forbidden_headers: Vec<String>,
    /// The exact body. The scenarios under `tck/wire` use this one.
    body: Option<JsonValue>,
    /// Objects of the body by dotted path, each with its exact keys in the order the request writes them.
    key_order: Vec<(String, Vec<String>)>,
    /// The exact parts of a `multipart/form-data` body, in order.
    multipart: Option<Vec<multipart::Part>>,
    /// Partial checks, for the live runners' self-test (`tck/smoke-selftest`).
    body_contains: Option<JsonValue>,
    body_absent_keys: Vec<String>,
}

#[derive(Debug, Clone)]
struct StreamChunkSpec {
    delay_ms: u64,
    data: Vec<u8>,
}

#[derive(Debug, Clone)]
struct ResponseSpec {
    /// `0` when the connection breaks before the head.
    status: u16,
    delay_headers_ms: u64,
    /// Each name with its lines, in order: a list of values is a header sent more than once.
    headers: BTreeMap<String, Vec<String>>,
    body_bytes: Option<Vec<u8>>,
    stream_chunks: Option<Vec<StreamChunkSpec>>,
    break_connection: Option<BreakConnection>,
}

/// Where the server closes the connection before the response is complete (RFC 9112 section 8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BreakConnection {
    /// The request is read and nothing is answered.
    BeforeHead,
    /// The last byte of a `Content-Length` body, or the last chunk of a chunked one, is missing.
    InBody,
}

#[derive(Debug, Clone)]
struct ExchangeSpec {
    expect_request: ExpectRequest,
    response: ResponseSpec,
}

#[derive(Debug, Clone)]
struct Scenario {
    id: String,
    /// How the session is served: plain HTTP when `None`.
    tls: Option<TlsMode>,
    exchanges: Vec<ExchangeSpec>,
}

#[derive(Debug)]
struct SessionState {
    scenario: Scenario,
    next_exchange: usize,
    errors: Vec<String>,
}

struct ServerState {
    scenarios: BTreeMap<String, Scenario>,
    sessions: Mutex<BTreeMap<String, SessionState>>,
    next_id: AtomicU64,
    addr: SocketAddr,
    tls_addrs: BTreeMap<TlsMode, SocketAddr>,
}

struct ParsedHttpRequest {
    method: String,
    path: String,
    query: BTreeMap<String, String>,
    headers: BTreeMap<String, String>,
    /// What the request got wrong before any expectation is checked: a query key or header name
    /// sent more than once (a repeat would otherwise hide behind the last value), a malformed
    /// percent-escape or non-UTF-8 query, a space before a header's colon. Verification fails on
    /// any.
    problems: Vec<String>,
    body: Vec<u8>,
}

fn load_scenarios(wire_dir: &Path) -> Result<BTreeMap<String, Scenario>, String> {
    let mut scenarios = BTreeMap::new();
    let entries = fs::read_dir(wire_dir)
        .map_err(|e| format!("failed to read wire dir {}: {e}", wire_dir.display()))?;
    let mut files: Vec<PathBuf> = Vec::new();
    for entry in entries {
        let path = entry.map_err(|e| format!("dir entry error: {e}"))?.path();
        if path.extension().and_then(std::ffi::OsStr::to_str) == Some("json") {
            files.push(path);
        }
    }
    files.sort();
    for file in files {
        let raw = fs::read_to_string(&file)
            .map_err(|e| format!("failed to read {}: {e}", file.display()))?;
        let doc = json::parse(&raw)
            .map_err(|e| format!("JSON parse error in {}: {e}", file.display()))?;
        let list = doc
            .get("scenarios")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| format!("missing scenarios array in {}", file.display()))?;
        for item in list {
            let scenario = parse_scenario(item)?;
            if scenarios.insert(scenario.id.clone(), scenario).is_some() {
                return Err(format!("duplicate scenario id in {}", file.display()));
            }
        }
    }
    Ok(scenarios)
}

fn parse_scenario(val: &JsonValue) -> Result<Scenario, String> {
    let id = val
        .get("id")
        .and_then(JsonValue::as_str)
        .ok_or("scenario missing id")?
        .to_string();
    let ex_arr = val
        .get("exchanges")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| format!("scenario {id} missing exchanges"))?;
    let mut exchanges = Vec::with_capacity(ex_arr.len());
    for ex in ex_arr {
        let req_v = ex
            .get("expect_request")
            .ok_or_else(|| format!("scenario {id} exchange missing expect_request"))?;
        let method = req_v
            .get("method")
            .and_then(JsonValue::as_str)
            .ok_or("expect_request missing method")?
            .to_string();
        let path = req_v
            .get("path")
            .and_then(JsonValue::as_str)
            .ok_or("expect_request missing path")?
            .to_string();
        let query = string_map(req_v.get("query"), false)?;
        let required_headers = string_map(req_v.get("required_headers"), true)?;
        let forbidden_headers = string_list(req_v.get("forbidden_headers"), true)?;
        let body = req_v.get("body").cloned();
        let key_order =
            key_order(req_v.get("key_order")).map_err(|e| format!("scenario {id}: {e}"))?;
        let multipart = req_v
            .get("multipart")
            .map(multipart::parse_expected)
            .transpose()
            .map_err(|e| format!("scenario {id}: {e}"))?;
        let body_contains = req_v.get("body_contains").cloned();
        let body_absent_keys = string_list(req_v.get("body_absent_keys"), false)?;

        let resp_v = ex
            .get("response")
            .ok_or_else(|| format!("scenario {id} exchange missing response"))?;
        let break_connection = match resp_v.get("break_connection").map(JsonValue::as_str) {
            None => None,
            Some(Some("before_head")) => Some(BreakConnection::BeforeHead),
            Some(Some("in_body")) => Some(BreakConnection::InBody),
            Some(_) => {
                return Err(format!(
                    "scenario {id}: break_connection must be before_head or in_body"
                ));
            }
        };
        let status = if break_connection == Some(BreakConnection::BeforeHead) {
            // Nothing is answered, so anything else stated about the answer would be ignored.
            let known = ["break_connection", "delay_headers_ms"];
            if resp_v
                .as_object()
                .is_none_or(|fields| fields.iter().any(|(key, _)| !known.contains(&key.as_str())))
            {
                return Err(format!(
                    "scenario {id}: a response that breaks before_head has no other field than delay_headers_ms"
                ));
            }
            0
        } else {
            let status_raw = resp_v
                .get("status")
                .and_then(JsonValue::as_u64)
                .ok_or("response missing status")?;
            u16::try_from(status_raw)
                .ok()
                .filter(|code| (100..=599).contains(code))
                .ok_or_else(|| format!("response status out of HTTP range: {status_raw}"))?
        };
        let delay_headers_ms = optional_u64(resp_v, "delay_headers_ms")?;
        let headers = header_lines(resp_v.get("headers"))?;
        let mut body_bytes = if let Some(bj) = resp_v.get("body_json") {
            Some(bj.to_json_string().into_bytes())
        } else if let Some(encoded) = resp_v.get("body_base64") {
            let encoded = encoded.as_str().ok_or("body_base64 must be a string")?;
            Some(
                multipart::decode_base64(encoded)
                    .ok_or_else(|| format!("scenario {id}: body_base64 is not base64"))?,
            )
        } else {
            resp_v
                .get("body_text")
                .and_then(JsonValue::as_str)
                .map(|s| s.as_bytes().to_vec())
        };
        if let Some(padding) = resp_v.get("body_padding_bytes").and_then(JsonValue::as_u64) {
            let padding = usize::try_from(padding).map_err(|_| "body_padding_bytes too large")?;
            let bytes = body_bytes.get_or_insert_with(Vec::new);
            let padded_len = bytes.len() + padding;
            bytes.resize(padded_len, b' ');
        }
        let stream_chunks = resp_v
            .get("stream_chunks")
            .and_then(JsonValue::as_array)
            .map(|arr| arr.iter().map(|c| parse_stream_chunk(&id, c)).collect())
            .transpose()?;
        if break_connection == Some(BreakConnection::InBody)
            && stream_chunks.is_none()
            && body_bytes.as_ref().is_none_or(Vec::is_empty)
        {
            return Err(format!(
                "scenario {id}: in_body needs a body or stream_chunks to cut off"
            ));
        }

        exchanges.push(ExchangeSpec {
            expect_request: ExpectRequest {
                method,
                path,
                query,
                required_headers,
                forbidden_headers,
                body,
                key_order,
                multipart,
                body_contains,
                body_absent_keys,
            },
            response: ResponseSpec {
                status,
                delay_headers_ms,
                headers,
                body_bytes,
                stream_chunks,
                break_connection,
            },
        });
    }
    let tls = val
        .get("tls")
        .map(|mode| TlsMode::parse(mode.as_str()))
        .transpose()
        .map_err(|e| format!("scenario {id}: {e}"))?;
    Ok(Scenario { tls, id, exchanges })
}

/// One of a response's `stream_chunks`: its delay, and its bytes as text or as base64.
fn parse_stream_chunk(id: &str, c: &JsonValue) -> Result<StreamChunkSpec, String> {
    let delay_ms = optional_u64(c, "delay_ms")?;
    let data = match (c.get("data"), c.get("data_base64")) {
        (Some(text), None) => text
            .as_str()
            .ok_or("stream_chunk data must be a string")?
            .as_bytes()
            .to_vec(),
        (None, Some(encoded)) => multipart::decode_base64(
            encoded
                .as_str()
                .ok_or("stream_chunk data_base64 must be a string")?,
        )
        .ok_or_else(|| format!("scenario {id}: data_base64 is not base64"))?,
        _ => {
            return Err(format!(
                "scenario {id}: a stream_chunk has data or data_base64"
            ));
        }
    };
    // An empty chunk would frame as the HTTP last-chunk and end the body early.
    if data.is_empty() {
        return Err(format!(
            "scenario {id}: stream_chunk data must not be empty"
        ));
    }
    Ok(StreamChunkSpec { delay_ms, data })
}

fn string_map(
    val: Option<&JsonValue>,
    lower_keys: bool,
) -> Result<BTreeMap<String, String>, String> {
    let mut map = BTreeMap::new();
    let Some(v) = val else { return Ok(map) };
    let obj = v.as_object().ok_or("expected JSON object for string map")?;
    for (k, val) in obj.iter() {
        let s = val
            .as_str()
            .ok_or("expected string value in map")?
            .to_string();
        let key = if lower_keys {
            k.to_ascii_lowercase()
        } else {
            k.clone()
        };
        map.insert(key, s);
    }
    Ok(map)
}

/// The headers of a response: each value is a string, or a list of strings for a header sent more than once.
fn header_lines(val: Option<&JsonValue>) -> Result<BTreeMap<String, Vec<String>>, String> {
    let Some(v) = val else {
        return Ok(BTreeMap::new());
    };
    let obj = v.as_object().ok_or("response headers must be an object")?;
    obj.iter()
        .map(|(name, value)| {
            let values = match value.as_str() {
                Some(one) => vec![one.to_string()],
                None => string_list(Some(value), false)?,
            };
            Ok((name.to_ascii_lowercase(), values))
        })
        .collect()
}

/// `key_order`: a JSON object of dotted paths, each with the list of keys its object holds, in order.
fn key_order(val: Option<&JsonValue>) -> Result<Vec<(String, Vec<String>)>, String> {
    let Some(v) = val else {
        return Ok(Vec::new());
    };
    let obj = v.as_object().ok_or("key_order must be an object")?;
    obj.iter()
        .map(|(path, keys)| {
            let keys = string_list(Some(keys), false)?;
            Ok((path.clone(), keys))
        })
        .collect()
}

fn string_list(val: Option<&JsonValue>, lower: bool) -> Result<Vec<String>, String> {
    let mut list = Vec::new();
    let Some(v) = val else { return Ok(list) };
    let arr = v.as_array().ok_or("expected JSON array for string list")?;
    for item in arr {
        let s = item.as_str().ok_or("expected string in list")?;
        list.push(if lower {
            s.to_ascii_lowercase()
        } else {
            s.to_string()
        });
    }
    Ok(list)
}

fn read_http_request(stream: impl Read) -> Result<Option<ParsedHttpRequest>, String> {
    let mut reader = BufReader::new(stream);
    let mut request_line = String::new();
    let n = reader
        .read_line(&mut request_line)
        .map_err(|e| format!("read request line: {e}"))?;
    if n == 0 {
        return Ok(None);
    }
    let parts: Vec<&str> = request_line
        .trim_end_matches(['\r', '\n'])
        .split(' ')
        .collect();
    if parts.len() < 2 {
        return Err(format!("malformed request line: {request_line:?}"));
    }
    // Methods are case-sensitive (RFC 9110 §9.1): compared as sent.
    let method = parts[0].to_string();
    let mut problems = Vec::new();
    let target = parts[1];
    let (raw_path, raw_query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), Some(q)),
        None => (target.to_string(), None),
    };
    let query = raw_query.map_or_else(BTreeMap::new, |qs| parse_query(qs, &mut problems));

    let mut headers = BTreeMap::new();
    loop {
        let mut line = String::new();
        let read = reader
            .read_line(&mut line)
            .map_err(|e| format!("read header: {e}"))?;
        if read == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((raw_name, value)) = trimmed.split_once(':') {
            // RFC 9112 §5.1: no whitespace between a field name and its colon.
            if raw_name != raw_name.trim() {
                problems.push(format!("header name {raw_name:?} has whitespace around it"));
            }
            let name = raw_name.trim().to_ascii_lowercase();
            if headers
                .insert(name.clone(), value.trim().to_string())
                .is_some()
            {
                problems.push(format!("header '{name}' was sent more than once"));
            }
        }
    }

    let mut body = Vec::new();
    if headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"))
    {
        loop {
            let mut size_line = String::new();
            reader
                .read_line(&mut size_line)
                .map_err(|e| format!("read chunk size: {e}"))?;
            let hex_len = size_line.trim().split(';').next().unwrap_or("").trim();
            let chunk_len = usize::from_str_radix(hex_len, 16)
                .map_err(|_| format!("invalid chunk length: {hex_len:?}"))?;
            if chunk_len == 0 {
                let mut trailer = String::new();
                let _ = reader.read_line(&mut trailer);
                break;
            }
            let mut chunk = vec![0u8; chunk_len];
            reader
                .read_exact(&mut chunk)
                .map_err(|e| format!("read chunk body: {e}"))?;
            body.extend_from_slice(&chunk);
            let mut crlf = [0u8; 2];
            reader
                .read_exact(&mut crlf)
                .map_err(|e| format!("read chunk CRLF: {e}"))?;
        }
    } else if let Some(len_str) = headers.get("content-length") {
        let len: usize = len_str
            .parse()
            .map_err(|_| format!("invalid content-length: {len_str}"))?;
        body.resize(len, 0);
        reader
            .read_exact(&mut body)
            .map_err(|e| format!("read body: {e}"))?;
    }

    Ok(Some(ParsedHttpRequest {
        method,
        path: raw_path,
        query,
        headers,
        problems,
        body,
    }))
}

/// The pairs of a request's query; a repeated key or a pair that is not percent-encoded UTF-8 is a
/// problem of the request.
fn parse_query(qs: &str, problems: &mut Vec<String>) -> BTreeMap<String, String> {
    let mut query = BTreeMap::new();
    for pair in qs.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        match (percent_decode(k), percent_decode(v)) {
            (Ok(key), Ok(value)) => {
                if query.insert(key.clone(), value).is_some() {
                    problems.push(format!("query param '{key}' was sent more than once"));
                }
            }
            _ => problems.push(format!(
                "query pair {pair:?} is not valid percent-encoded UTF-8"
            )),
        }
    }
    query
}

/// Decodes a query component: `+` is a space and `%` takes exactly two hex digits
/// (`from_str_radix` alone would take `%+4`). The bytes must be UTF-8.
fn percent_decode(s: &str) -> Result<String, ()> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' => {
                let hex = bytes.get(i + 1..i + 3).ok_or(())?;
                if !hex.iter().all(u8::is_ascii_hexdigit) {
                    return Err(());
                }
                let hex = std::str::from_utf8(hex).map_err(|_| ())?;
                out.push(u8::from_str_radix(hex, 16).map_err(|_| ())?);
                i += 3;
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8(out).map_err(|_| ())
}

/// An optional non-negative integer field: absent is `0`; present but not a `u64` (`1e3`,
/// `250.0`, `-1`) fails the scenario instead of silently meaning no delay.
fn optional_u64(obj: &JsonValue, key: &str) -> Result<u64, String> {
    match obj.get(key) {
        None => Ok(0),
        Some(v) => v.as_u64().ok_or_else(|| {
            format!(
                "{key} must be a non-negative integer, got {}",
                v.to_json_string()
            )
        }),
    }
}

fn status_reason(code: u16) -> &'static str {
    match code {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        402 => "Payment Required",
        403 => "Forbidden",
        404 => "Not Found",
        408 => "Request Timeout",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Status",
    }
}

fn write_json_response(stream: &mut impl Write, status: u16, body: &JsonValue) {
    let bytes = body.to_json_string().into_bytes();
    let head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        status_reason(status),
        bytes.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(&bytes);
    let _ = stream.flush();
}

fn verify_request_against_expectation(
    idx: usize,
    expected: &ExpectRequest,
    actual: &ParsedHttpRequest,
    vendor_path: &str,
) -> Vec<String> {
    let mut errs = Vec::new();
    if actual.method != expected.method {
        errs.push(format!(
            "exchange[{idx}]: expected method {}, got {}",
            expected.method, actual.method
        ));
    }
    if vendor_path != expected.path {
        errs.push(format!(
            "exchange[{idx}]: expected path {}, got {vendor_path}",
            expected.path
        ));
    }
    for problem in &actual.problems {
        errs.push(format!("exchange[{idx}]: {problem}"));
    }
    // Two rules of every request (spec section 6.1), whatever the scenario states.
    if actual.headers.get("accept-encoding").map(String::as_str) != Some("identity") {
        errs.push(format!(
            "exchange[{idx}]: header 'accept-encoding' must be 'identity', got {:?}",
            actual.headers.get("accept-encoding")
        ));
    }
    if actual.headers.contains_key("cookie") {
        errs.push(format!("exchange[{idx}]: header 'cookie' was sent"));
    }
    for (k, v) in &expected.query {
        match actual.query.get(k) {
            Some(av) if av == v => {}
            Some(av) => errs.push(format!(
                "exchange[{idx}]: query '{k}' expected '{v}', got '{av}'"
            )),
            None => errs.push(format!("exchange[{idx}]: missing query param '{k}'")),
        }
    }
    for k in actual.query.keys() {
        if !expected.query.contains_key(k) {
            errs.push(format!("exchange[{idx}]: unexpected query param '{k}'"));
        }
    }
    for (h, v) in &expected.required_headers {
        match actual.headers.get(h) {
            Some(av) if av == v || (h == "content-type" && av.starts_with(v.as_str())) => {}
            Some(av) => errs.push(format!(
                "exchange[{idx}]: header '{h}' expected '{v}', got '{av}'"
            )),
            None => errs.push(format!("exchange[{idx}]: missing required header '{h}'")),
        }
    }
    for h in &expected.forbidden_headers {
        if actual.headers.contains_key(h) {
            errs.push(format!("exchange[{idx}]: forbidden header '{h}' was sent"));
        }
    }
    if let Some(parts) = &expected.multipart {
        let content_type = actual
            .headers
            .get("content-type")
            .map_or("", String::as_str);
        match multipart::read(content_type, &actual.body) {
            Ok(sent) if sent == *parts => {}
            Ok(sent) => errs.push(format!(
                "exchange[{idx}]: multipart parts differ, got {sent:?}"
            )),
            Err(e) => errs.push(format!("exchange[{idx}]: multipart body: {e}")),
        }
    }
    verify_json_body(idx, expected, &actual.body, &mut errs);
    errs
}

/// The expectations on a JSON request body: the exact body, the parts it must contain, and the
/// keys it must not have. A body that is not JSON fails them all.
fn verify_json_body(idx: usize, expected: &ExpectRequest, body: &[u8], errs: &mut Vec<String>) {
    if expected.body.is_none()
        && expected.key_order.is_empty()
        && expected.body_contains.is_none()
        && expected.body_absent_keys.is_empty()
    {
        return;
    }
    let text = std::str::from_utf8(body).map_err(|e| format!("not UTF-8: {e}"));
    match text
        .clone()
        .and_then(|text| json::parse(text).map_err(|e| e.to_string()))
    {
        Ok(actual_json) => {
            if let Ok(text) = text {
                for (path, keys) in &expected.key_order {
                    match json::keys_in_order(text, path) {
                        Ok(Some(sent)) if sent == *keys => {}
                        Ok(Some(sent)) => errs.push(format!(
                            "exchange[{idx}]: the keys of '{path}' are {sent:?}, expected {keys:?} in that order"
                        )),
                        Ok(None) => errs.push(format!("exchange[{idx}]: the body has no object at '{path}'")),
                        Err(e) => errs.push(format!("exchange[{idx}]: {e}")),
                    }
                }
            }
            if expected
                .body
                .as_ref()
                .is_some_and(|exact| *exact != actual_json)
            {
                errs.push(format!(
                    "exchange[{idx}]: request body differs, got {}",
                    String::from_utf8_lossy(body)
                ));
            }
            if let Some(ref exp_body) = expected.body_contains {
                assert_contains(
                    &format!("exchange[{idx}].body"),
                    exp_body,
                    &actual_json,
                    errs,
                );
            }
            for absent in &expected.body_absent_keys {
                if body_has_path(&actual_json, absent) {
                    errs.push(format!(
                        "exchange[{idx}]: forbidden body key '{absent}' was present"
                    ));
                }
            }
        }
        Err(e) => errs.push(format!(
            "exchange[{idx}]: request body is not valid JSON: {e}"
        )),
    }
}

/// True when `path` names a key present in `body`: a top-level key (`tools`) or a dotted path through nested
/// objects (`thinking.budget_tokens`), where a numeric segment indexes an array (`contents.1.parts.0.functionCall.id`).
fn body_has_path(body: &JsonValue, path: &str) -> bool {
    let mut current = body;
    for key in path.split('.') {
        let next = match current {
            JsonValue::Array(items) => key.parse::<usize>().ok().and_then(|i| items.get(i)),
            _ => current.get(key),
        };
        match next {
            Some(next) => current = next,
            None => return false,
        }
    }
    true
}

/// Answers with `{"error": message}`.
fn write_error(stream: &mut impl Write, status: u16, message: String) {
    let mut m = Object::default();
    m.insert("error".into(), JsonValue::String(message));
    write_json_response(stream, status, &JsonValue::Object(m));
}

/// `POST /__tck/session`: a session for the scenario the body names, with its base URL.
fn begin_session(stream: &mut impl Write, state: &ServerState, req: &ParsedHttpRequest) {
    let body_str = String::from_utf8_lossy(&req.body);
    let parsed = match json::parse(&body_str) {
        Ok(v) => v,
        Err(e) => return write_error(stream, 400, format!("invalid JSON: {e}")),
    };
    let Some(scenario_id) = parsed.get("scenario_id").and_then(JsonValue::as_str) else {
        return write_error(stream, 400, "missing scenario_id".into());
    };
    let Some(scenario) = state.scenarios.get(scenario_id).cloned() else {
        return write_error(stream, 404, format!("unknown scenario_id: {scenario_id}"));
    };
    let origin = match scenario.tls {
        None => format!("http://{}", state.addr),
        Some(mode) => format!("https://{}", state.tls_addrs[&mode]),
    };
    let sid = format!("sess-{}", state.next_id.fetch_add(1, Ordering::Relaxed) + 1);
    state.sessions.lock().unwrap().insert(
        sid.clone(),
        SessionState {
            scenario,
            next_exchange: 0,
            errors: Vec::new(),
        },
    );
    let mut m = Object::default();
    m.insert("session_id".into(), JsonValue::String(sid.clone()));
    m.insert(
        "base_url".into(),
        JsonValue::String(format!("{origin}/s/{sid}")),
    );
    write_json_response(stream, 200, &JsonValue::Object(m));
}

/// `POST /__tck/session/{sid}/verify`: ends the session, with what went wrong in it, a missing
/// exchange too.
fn verify_session(stream: &mut impl Write, state: &ServerState, sid: &str) {
    let mut sessions = state.sessions.lock().unwrap();
    let Some(mut sess) = sessions.remove(sid) else {
        return write_error(stream, 404, format!("unknown session_id: {sid}"));
    };
    let expected_count = sess.scenario.exchanges.len();
    if sess.next_exchange != expected_count {
        sess.errors.push(format!(
            "scenario '{}': expected {} exchange(s), completed {}",
            sess.scenario.id, expected_count, sess.next_exchange
        ));
    }
    let ok = sess.errors.is_empty();
    let mut m = Object::default();
    m.insert("ok".into(), JsonValue::Bool(ok));
    m.insert(
        "exchanges_completed".into(),
        JsonValue::Number(sess.next_exchange.to_string()),
    );
    m.insert(
        "errors".into(),
        JsonValue::Array(sess.errors.into_iter().map(JsonValue::String).collect()),
    );
    write_json_response(stream, 200, &JsonValue::Object(m));
}

/// `/s/{sid}/...`: the session's next exchange. The request is checked against what the exchange
/// expects, and the exchange's response is returned; `None` once an error answer went out.
fn next_exchange(
    stream: &mut impl Write,
    state: &ServerState,
    req: &ParsedHttpRequest,
    rest: &str,
) -> Option<ResponseSpec> {
    let (sid, vendor_path) = match rest.find('/') {
        Some(pos) => (&rest[..pos], &rest[pos..]),
        None => (rest, "/"),
    };
    let mut sessions = state.sessions.lock().unwrap();
    let Some(sess) = sessions.get_mut(sid) else {
        write_error(stream, 404, format!("unknown session_id: {sid}"));
        return None;
    };
    let idx = sess.next_exchange;
    let Some(ex) = sess.scenario.exchanges.get(idx).cloned() else {
        sess.errors.push(format!(
            "unexpected extra request #{}: {} {}",
            idx + 1,
            req.method,
            vendor_path
        ));
        write_error(stream, 500, "unexpected extra request".into());
        return None;
    };
    sess.next_exchange += 1;
    let errs = verify_request_against_expectation(idx, &ex.expect_request, req, vendor_path);
    sess.errors.extend(errs);
    Some(ex.response)
}

/// Writes each header into `head`, one line for each of its values.
fn push_header_lines(head: &mut String, headers: &BTreeMap<String, Vec<String>>) {
    for (name, values) in headers {
        for value in values {
            head.push_str(&format!("{name}: {value}\r\n"));
        }
    }
}

/// Sends a scripted response after its delay: chunked when it streams, with a `Content-Length`
/// otherwise, and broken off where it says (RFC 9112 section 8).
fn send_response(stream: &mut impl Write, response_spec: ResponseSpec) {
    if response_spec.delay_headers_ms > 0 {
        thread::sleep(Duration::from_millis(response_spec.delay_headers_ms));
    }
    let cut = match response_spec.break_connection {
        Some(BreakConnection::BeforeHead) => return,
        Some(BreakConnection::InBody) => true,
        None => false,
    };
    if let Some(chunks) = response_spec.stream_chunks {
        let mut head = format!(
            "HTTP/1.1 {} {}\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n",
            response_spec.status,
            status_reason(response_spec.status)
        );
        push_header_lines(&mut head, &response_spec.headers);
        if !response_spec.headers.contains_key("content-type") {
            head.push_str("content-type: text/event-stream\r\n");
        }
        head.push_str("\r\n");
        if stream.write_all(head.as_bytes()).is_err() || stream.flush().is_err() {
            return;
        }
        for chunk in chunks {
            if chunk.delay_ms > 0 {
                thread::sleep(Duration::from_millis(chunk.delay_ms));
            }
            let bytes = chunk.data.as_slice();
            let frame = format!("{:x}\r\n", bytes.len());
            if stream.write_all(frame.as_bytes()).is_err()
                || stream.write_all(bytes).is_err()
                || stream.write_all(b"\r\n").is_err()
                || stream.flush().is_err()
            {
                return;
            }
        }
        if !cut {
            let _ = stream.write_all(b"0\r\n\r\n");
            let _ = stream.flush();
        }
    } else {
        let body = response_spec.body_bytes.unwrap_or_default();
        let mut head = format!(
            "HTTP/1.1 {} {}\r\nContent-Length: {}\r\nConnection: close\r\n",
            response_spec.status,
            status_reason(response_spec.status),
            body.len()
        );
        push_header_lines(&mut head, &response_spec.headers);
        head.push_str("\r\n");
        let _ = stream.write_all(head.as_bytes());
        let sent = body.len().saturating_sub(usize::from(cut));
        let _ = stream.write_all(&body[..sent]);
        let _ = stream.flush();
    }
}

fn handle_connection(stream: &mut (impl Read + Write), state: &ServerState) {
    let req = match read_http_request(&mut *stream) {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err(e) => return write_error(stream, 400, e),
    };

    if req.method == "GET" && req.path == "/__tck/health" {
        let mut m = Object::default();
        m.insert("ok".into(), JsonValue::Bool(true));
        m.insert(
            "scenarios".into(),
            JsonValue::Number(state.scenarios.len().to_string()),
        );
        write_json_response(stream, 200, &JsonValue::Object(m));
    } else if req.method == "POST" && req.path == "/__tck/session" {
        begin_session(stream, state, &req);
    } else if req.method == "POST"
        && let Some(rest) = req.path.strip_prefix("/__tck/session/")
        && let Some(sid) = rest.strip_suffix("/verify")
    {
        verify_session(stream, state, sid);
    } else if let Some(rest) = req.path.strip_prefix("/s/") {
        // The session's lock is let go before the response's delays.
        if let Some(response_spec) = next_exchange(stream, state, &req, rest) {
            send_response(stream, response_spec);
        }
    } else {
        write_error(stream, 404, "not found".into());
    }
}

/// Accepts connections for good, each on a thread of its own.
fn serve(listener: &TcpListener, handle: impl Fn(TcpStream) + Clone + Send + 'static) {
    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let handle = handle.clone();
                let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
                thread::spawn(move || handle(stream));
            }
            Err(e) => eprintln!("accept error: {e}"),
        }
    }
}

fn start_server(wire_dir: &Path, port: u16) -> Result<(TcpListener, Arc<ServerState>), String> {
    let scenarios = load_scenarios(wire_dir)?;
    let listener = TcpListener::bind(("127.0.0.1", port))
        .map_err(|e| format!("failed to bind 127.0.0.1:{port}: {e}"))?;
    let addr = listener
        .local_addr()
        .map_err(|e| format!("local_addr failed: {e}"))?;
    let mut tls_listeners = Vec::new();
    let mut tls_addrs = BTreeMap::new();
    for mode in TlsMode::ALL {
        let config = tls::server_config(mode)?;
        let listener =
            TcpListener::bind(("127.0.0.1", 0)).map_err(|e| format!("bind for {mode:?}: {e}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("local_addr for {mode:?}: {e}"))?;
        tls_addrs.insert(mode, addr);
        tls_listeners.push((listener, config));
    }
    let state = Arc::new(ServerState {
        scenarios,
        sessions: Mutex::new(BTreeMap::new()),
        next_id: AtomicU64::new(0),
        addr,
        tls_addrs,
    });
    for (listener, config) in tls_listeners {
        let state = Arc::clone(&state);
        thread::spawn(move || {
            serve(&listener, move |stream| {
                // A handshake that fails shows as a missing exchange, or as none when none is expected.
                if let Ok(mut stream) = tls::accept(stream, &config) {
                    handle_connection(&mut stream, &state);
                    stream.conn.send_close_notify();
                    let _ = stream.flush();
                }
            });
        });
    }
    Ok((listener, state))
}

fn main() {
    let mut wire_dir = PathBuf::from("tck/wire");
    let mut port: u16 = 0;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--wire-dir" => {
                wire_dir = PathBuf::from(args.next().expect("--wire-dir requires a path"));
            }
            "--port" => {
                port = args
                    .next()
                    .expect("--port requires a number")
                    .parse()
                    .expect("invalid --port");
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }

    let (listener, state) = start_server(&wire_dir, port).unwrap_or_else(|e| {
        eprintln!("tck-server startup error: {e}");
        std::process::exit(1);
    });
    println!("TCK_SERVER_URL=http://{}", state.addr);
    let _ = std::io::stdout().flush();

    serve(&listener, move |mut stream| {
        handle_connection(&mut stream, &state)
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw_http(addr: SocketAddr, req: &str) -> String {
        let mut s = TcpStream::connect(addr).expect("connect");
        s.write_all(req.as_bytes()).expect("write");
        s.flush().expect("flush");
        let mut out = String::new();
        s.read_to_string(&mut out).expect("read");
        out
    }

    #[test]
    fn loads_repo_wire_scenarios_and_verifies_session_lifecycle() {
        let wire_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../wire");
        let (listener, state) = start_server(&wire_dir, 0).expect("start server");
        let addr = state.addr;
        // Every wire scenario the manifest lists must have been loaded, and nothing else.
        let manifest_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../manifest.json");
        let manifest = json::parse(&fs::read_to_string(manifest_path).expect("read manifest"))
            .expect("parse manifest");
        let mut manifest_wire_ids = Vec::new();
        for suite in manifest
            .get("suites")
            .and_then(JsonValue::as_array)
            .expect("manifest suites")
        {
            if suite.get("layer").and_then(JsonValue::as_str) == Some("wire") {
                for id in suite
                    .get("cases")
                    .and_then(JsonValue::as_array)
                    .expect("suite cases")
                {
                    manifest_wire_ids.push(id.as_str().expect("case id").to_string());
                }
            }
        }
        assert!(!manifest_wire_ids.is_empty());
        for id in &manifest_wire_ids {
            assert!(
                state.scenarios.contains_key(id),
                "manifest lists unloaded scenario {id}"
            );
        }
        assert_eq!(state.scenarios.len(), manifest_wire_ids.len());

        let st = Arc::clone(&state);
        thread::spawn(move || {
            for mut incoming in listener.incoming().flatten() {
                let s = Arc::clone(&st);
                thread::spawn(move || handle_connection(&mut incoming, &s));
            }
        });

        // 1. Health check
        let health = raw_http(
            addr,
            "GET /__tck/health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        );
        assert!(health.starts_with("HTTP/1.1 200 OK"));
        assert!(health.contains("\"ok\":true"));

        // 2. Begin session for loopback authless chat scenario
        let begin_body = r#"{"scenario_id":"wire/openai-chat/loopback-authless-unary"}"#;
        let begin = raw_http(
            addr,
            &format!(
                "POST /__tck/session HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{begin_body}",
                begin_body.len()
            ),
        );
        let (_, json_body) = begin.split_once("\r\n\r\n").unwrap();
        let sess_val = json::parse(json_body).unwrap();
        let sid = sess_val.get("session_id").unwrap().as_str().unwrap();

        // 3. Execute matching vendor request (no Authorization header)
        let req_body = r#"{"model":"qwen3-coder","messages":[{"role":"user","content":"Hello local"}],"max_tokens":64,"stream":false,"temperature":0.2}"#;
        let vendor = raw_http(
            addr,
            &format!(
                "POST /s/{sid}/v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept-Encoding: identity\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{req_body}",
                req_body.len()
            ),
        );
        assert!(vendor.starts_with("HTTP/1.1 200 OK"));
        assert!(vendor.contains("Hi from local!"));

        // 4. Verify session passed with zero errors
        let verify = raw_http(
            addr,
            &format!(
                "POST /__tck/session/{sid}/verify HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n"
            ),
        );
        let (_, v_body) = verify.split_once("\r\n\r\n").unwrap();
        let v_json = json::parse(v_body).unwrap();
        assert_eq!(v_json.get("ok"), Some(&JsonValue::Bool(true)));

        // 5. Negative check: sending forbidden Authorization header fails verify
        let begin2 = raw_http(
            addr,
            &format!(
                "POST /__tck/session HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{begin_body}",
                begin_body.len()
            ),
        );
        let (_, b2) = begin2.split_once("\r\n\r\n").unwrap();
        let sid2 = json::parse(b2)
            .unwrap()
            .get("session_id")
            .unwrap()
            .as_str()
            .unwrap()
            .to_string();
        let _ = raw_http(
            addr,
            &format!(
                "POST /s/{sid2}/v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer leaked\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{req_body}",
                req_body.len()
            ),
        );
        let verify2 = raw_http(
            addr,
            &format!(
                "POST /__tck/session/{sid2}/verify HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n"
            ),
        );
        let (_, v2_body) = verify2.split_once("\r\n\r\n").unwrap();
        let v2_json = json::parse(v2_body).unwrap();
        assert_eq!(v2_json.get("ok"), Some(&JsonValue::Bool(false)));
        assert!(v2_body.contains("forbidden header 'authorization'"));

        // 6. Zero-exchange pre-flight scenario passes when no HTTP request is made
        let pf_begin_body = r#"{"scenario_id":"wire/preflight/err-empty-model"}"#;
        let pf_begin = raw_http(
            addr,
            &format!(
                "POST /__tck/session HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{pf_begin_body}",
                pf_begin_body.len()
            ),
        );
        let (_, pf_b) = pf_begin.split_once("\r\n\r\n").unwrap();
        let pf_sid = json::parse(pf_b)
            .unwrap()
            .get("session_id")
            .unwrap()
            .as_str()
            .unwrap()
            .to_string();
        let pf_verify = raw_http(
            addr,
            &format!(
                "POST /__tck/session/{pf_sid}/verify HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n"
            ),
        );
        let (_, pf_v_body) = pf_verify.split_once("\r\n\r\n").unwrap();
        let pf_v_json = json::parse(pf_v_body).unwrap();
        assert_eq!(pf_v_json.get("ok"), Some(&JsonValue::Bool(true)));
        assert_eq!(
            pf_v_json.get("exchanges_completed"),
            Some(&JsonValue::Number("0".into()))
        );
    }

    fn expect_post(path: &str) -> ExpectRequest {
        ExpectRequest {
            method: "POST".into(),
            path: path.into(),
            query: BTreeMap::new(),
            required_headers: BTreeMap::new(),
            forbidden_headers: Vec::new(),
            body: None,
            key_order: Vec::new(),
            multipart: None,
            body_contains: None,
            body_absent_keys: Vec::new(),
        }
    }

    fn sent(method: &str, raw_head: &str) -> ParsedHttpRequest {
        sent_raw(&format!(
            "{method} /v1/x{raw_head}\r\naccept-encoding: identity"
        ))
    }

    fn sent_raw(raw_head: &str) -> ParsedHttpRequest {
        let head = format!("{raw_head}\r\n\r\n");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(addr).unwrap();
        client.write_all(head.as_bytes()).unwrap();
        let (server_side, _) = listener.accept().unwrap();
        read_http_request(&server_side).unwrap().unwrap()
    }

    #[test]
    fn verify_refuses_a_repeated_header_or_query_key_and_a_lower_case_method() {
        let ok = sent("POST", "?a=1 HTTP/1.1\r\nx-k: v");
        let mut exp = expect_post("/v1/x");
        exp.query.insert("a".into(), "1".into());
        exp.required_headers.insert("x-k".into(), "v".into());
        assert!(verify_request_against_expectation(0, &exp, &ok, "/v1/x").is_empty());

        let repeated_query = sent("POST", "?a=1&a=1 HTTP/1.1\r\nx-k: v");
        let errs = verify_request_against_expectation(0, &exp, &repeated_query, "/v1/x");
        assert!(
            errs.iter()
                .any(|e| e.contains("query param 'a' was sent more than once")),
            "{errs:?}"
        );

        let repeated_header = sent("POST", "?a=1 HTTP/1.1\r\nx-k: v\r\nX-K: v");
        let errs = verify_request_against_expectation(0, &exp, &repeated_header, "/v1/x");
        assert!(
            errs.iter()
                .any(|e| e.contains("header 'x-k' was sent more than once")),
            "{errs:?}"
        );

        let bad_escape = sent("POST", "?a=%+1 HTTP/1.1\r\nx-k: v");
        let errs = verify_request_against_expectation(0, &exp, &bad_escape, "/v1/x");
        assert!(
            errs.iter()
                .any(|e| e.contains("not valid percent-encoded UTF-8")),
            "{errs:?}"
        );

        let bad_utf8 = sent("POST", "?a=%ff HTTP/1.1\r\nx-k: v");
        let errs = verify_request_against_expectation(0, &exp, &bad_utf8, "/v1/x");
        assert!(
            errs.iter()
                .any(|e| e.contains("not valid percent-encoded UTF-8")),
            "{errs:?}"
        );

        let space_before_colon = sent("POST", "?a=1 HTTP/1.1\r\nx-k : v");
        let errs = verify_request_against_expectation(0, &exp, &space_before_colon, "/v1/x");
        assert!(
            errs.iter().any(|e| e.contains("has whitespace around it")),
            "{errs:?}"
        );

        let lower = sent("post", "?a=1 HTTP/1.1\r\nx-k: v");
        let errs = verify_request_against_expectation(0, &exp, &lower, "/v1/x");
        assert!(
            errs.iter()
                .any(|e| e.contains("expected method POST, got post")),
            "{errs:?}"
        );
    }

    #[test]
    fn verify_refuses_a_request_for_another_coding_or_with_a_cookie() {
        let exp = expect_post("/v1/x");
        for (headers, refusal) in [
            ("", "'accept-encoding' must be 'identity'"),
            (
                "\r\naccept-encoding: gzip, deflate",
                "'accept-encoding' must be 'identity'",
            ),
            (
                "\r\naccept-encoding: identity\r\ncookie: a=1",
                "'cookie' was sent",
            ),
        ] {
            let request = sent_raw(&format!("POST /v1/x HTTP/1.1{headers}"));
            let errs = verify_request_against_expectation(0, &exp, &request, "/v1/x");
            assert_eq!(errs.len(), 1, "{errs:?}");
            assert!(errs[0].contains(refusal), "{errs:?}");
        }
    }

    #[test]
    fn a_response_header_with_a_list_is_sent_once_for_each_value() {
        let headers =
            json::parse(r#"{"Retry-After": ["1", "2"], "x-request-id": "r"}"#).expect("headers");
        let mut head = String::new();
        push_header_lines(&mut head, &header_lines(Some(&headers)).expect("lines"));
        assert_eq!(
            head,
            "retry-after: 1\r\nretry-after: 2\r\nx-request-id: r\r\n"
        );
    }

    #[test]
    fn verify_refuses_a_body_that_differs_anywhere() {
        let mut exp = expect_post("/v1/x");
        exp.body = Some(json::parse(r#"{"model":"m","reasoning":{"effort":"low"}}"#).unwrap());
        let errors = |body: &str| {
            let mut request = sent("POST", " HTTP/1.1");
            request.body = body.as_bytes().to_vec();
            verify_request_against_expectation(0, &exp, &request, "/v1/x")
        };
        // Key order does not matter.
        assert!(errors(r#"{"reasoning":{"effort":"low"},"model":"m"}"#).is_empty());
        for wrong in [
            r#"{"model":"m","reasoning":{"effort":"low"},"extra":1}"#,
            r#"{"model":"m","reasoning":{"effort":"high"}}"#,
            r#"{"model":"m"}"#,
        ] {
            let errs = errors(wrong);
            assert_eq!(errs.len(), 1, "{errs:?}");
            assert!(errs[0].contains("request body differs"), "{errs:?}");
        }
    }

    #[test]
    fn verify_refuses_keys_out_of_the_stated_order() {
        let mut exp = expect_post("/v1/x");
        exp.key_order = vec![
            ("questions".into(), vec!["b".into(), "a".into()]),
            ("questions.b.criteria".into(), vec!["z".into(), "y".into()]),
        ];
        let errors = |body: &str| {
            let mut request = sent("POST", " HTTP/1.1");
            request.body = body.as_bytes().to_vec();
            verify_request_against_expectation(0, &exp, &request, "/v1/x")
        };
        assert!(errors(r#"{"questions":{"b":{"criteria":{"z":1,"y":2}},"a":{}}}"#).is_empty());
        let errs = errors(r#"{"questions":{"a":{},"b":{"criteria":{"z":1,"y":2}}}}"#);
        assert_eq!(errs.len(), 1, "{errs:?}");
        assert!(errs[0].contains("the keys of 'questions'"), "{errs:?}");
        let errs = errors(r#"{"questions":{"b":{"criteria":{"y":2,"z":1}},"a":{}}}"#);
        assert_eq!(errs.len(), 1, "{errs:?}");
        assert!(errs[0].contains("questions.b.criteria"), "{errs:?}");
        let errs = errors(r#"{"questions":{"b":{},"a":{}}}"#);
        assert!(errs[0].contains("no object at"), "{errs:?}");
    }

    #[test]
    fn scenario_with_an_empty_stream_chunk_is_refused() {
        let scenario = json::parse(
            r#"{"id":"s","exchanges":[{"expect_request":{"method":"POST","path":"/p"},
            "response":{"status":200,"stream_chunks":[{"data":"data: x\n\n"},{"data":""}]}}]}"#,
        )
        .unwrap();
        let err = parse_scenario(&scenario).unwrap_err();
        assert!(err.contains("stream_chunk data must not be empty"), "{err}");
    }

    #[test]
    fn scenario_that_breaks_the_connection_is_parsed() {
        let parse = |response: &str| {
            let scenario = json::parse(&format!(
                r#"{{"id":"s","exchanges":[{{"expect_request":{{"method":"POST","path":"/p"}},
                "response":{response}}}]}}"#
            ))
            .unwrap();
            parse_scenario(&scenario).map(|s| {
                (
                    s.exchanges[0].response.status,
                    s.exchanges[0].response.break_connection,
                )
            })
        };
        assert_eq!(
            parse(r#"{"break_connection":"before_head"}"#),
            Ok((0, Some(BreakConnection::BeforeHead)))
        );
        assert_eq!(
            parse(r#"{"break_connection":"before_head","delay_headers_ms":5}"#),
            Ok((0, Some(BreakConnection::BeforeHead)))
        );
        assert_eq!(
            parse(r#"{"status":200,"body_text":"x","break_connection":"in_body"}"#),
            Ok((200, Some(BreakConnection::InBody)))
        );
        assert!(
            parse(r#"{"break_connection":"in_body"}"#)
                .unwrap_err()
                .contains("status")
        );
        assert!(
            parse(r#"{"status":200,"break_connection":"before_head"}"#)
                .unwrap_err()
                .contains("no other field")
        );
        assert!(
            parse(r#"{"status":200,"break_connection":"in_body"}"#)
                .unwrap_err()
                .contains("to cut off")
        );
        assert!(
            parse(r#"{"status":200,"break_connection":"later"}"#)
                .unwrap_err()
                .contains("break_connection")
        );
    }

    #[test]
    fn scenario_with_a_delay_that_is_not_a_u64_is_refused() {
        for (field, value) in [("delay_headers_ms", "1e3"), ("delay_headers_ms", "250.0")] {
            let scenario = json::parse(&format!(
                r#"{{"id":"s","exchanges":[{{"expect_request":{{"method":"POST","path":"/p"}},
                "response":{{"status":200,"{field}":{value}}}}}]}}"#
            ))
            .unwrap();
            let err = parse_scenario(&scenario).unwrap_err();
            assert!(err.contains("must be a non-negative integer"), "{err}");
        }
        let scenario = json::parse(
            r#"{"id":"s","exchanges":[{"expect_request":{"method":"POST","path":"/p"},
            "response":{"status":200,"stream_chunks":[{"data":"x","delay_ms":-1}]}}]}"#,
        )
        .unwrap();
        assert!(parse_scenario(&scenario).unwrap_err().contains("delay_ms"));
    }

    #[test]
    fn absent_keys_match_top_level_keys_and_dotted_paths() {
        let body = json::parse(r#"{"tools":[],"thinking":{"type":"adaptive"}}"#).expect("parse");
        assert!(body_has_path(&body, "tools"));
        assert!(body_has_path(&body, "thinking.type"));
        assert!(!body_has_path(&body, "thinking.budget_tokens"));
        assert!(!body_has_path(&body, "stream"));
        assert!(!body_has_path(&body, "tools.length"));
    }

    #[test]
    fn absent_keys_index_arrays_with_numeric_segments() {
        let body =
            json::parse(r#"{"contents":[{"parts":[{"functionCall":{"id":"x","name":"f"}}]}]}"#)
                .expect("parse");
        assert!(body_has_path(&body, "contents.0.parts.0.functionCall.id"));
        assert!(!body_has_path(&body, "contents.1.parts.0.functionCall.id"));
        assert!(!body_has_path(
            &body,
            "contents.0.parts.0.functionResponse.id"
        ));
        assert!(!body_has_path(&body, "contents.x.parts"));
    }

    #[test]
    fn loads_repo_smoke_selftest_scenarios() {
        let smoke_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("smoke-selftest");
        let scenarios = load_scenarios(&smoke_dir).expect("load smoke-selftest scenarios");
        // Five checks, tool_roundtrip with two exchanges; anthropic, openai and gemini add
        // prompt_cache's two and their edge checks (openai's top_k,
        // anthropic's sampling and gemini's reasoning none are refused before the network, openai has no web fetch, and
        // anthropic has no embeddings, no speech to text and no images; only gemini has text to
        // speech, and only openai decisions, three calls). A System One server only decides.
        for (id, exchanges) in [
            ("smoke/openai", 52),
            ("smoke/gemini", 50),
            ("smoke/anthropic", 43),
            ("smoke/openrouter", 6),
            ("smoke/azure", 6),
            ("smoke/compat", 6),
            ("smoke/system_one", 1),
        ] {
            let sc = scenarios
                .get(id)
                .unwrap_or_else(|| panic!("missing smoke selftest scenario {id}"));
            assert_eq!(
                sc.exchanges.len(),
                exchanges,
                "smoke selftest scenario {id} must define {exchanges} exchanges"
            );
        }
    }
}
