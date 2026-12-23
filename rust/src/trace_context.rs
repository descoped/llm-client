//! The trace context of a request (`spec/v0.3.md` §6.7).

use reqwest::RequestBuilder;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// The [W3C Trace Context](https://www.w3.org/TR/trace-context/) headers of one HTTP attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceContext {
    pub traceparent: String,
    pub tracestate: Option<String>,
}

/// Gives each HTTP attempt its trace context.
///
/// It is called on the thread that polls the call, so the thread-locals of an active span are visible.
/// It must not block. A panic inside it is contained: the attempt goes out without the headers.
pub trait TraceContextSource: Send + Sync + fmt::Debug {
    fn trace_context(&self) -> Option<TraceContext>;
}

/// Adds the headers whose values pass their check.
pub(crate) fn add_headers(
    source: Option<&dyn TraceContextSource>,
    request: RequestBuilder,
) -> RequestBuilder {
    let Some(source) = source else {
        return request;
    };
    let given = catch_unwind(AssertUnwindSafe(|| source.trace_context()));
    let Some(context) = given.ok().flatten() else {
        return request;
    };
    if !is_traceparent(&context.traceparent) {
        return request;
    }
    let request = request.header("traceparent", context.traceparent);
    match context.tracestate {
        Some(state) if is_tracestate(&state) => request.header("tracestate", state),
        _ => request,
    }
}

fn is_traceparent(value: &str) -> bool {
    let parts: Vec<&str> = value.split('-').collect();
    let [version, trace_id, parent_id, flags] = parts[..] else {
        return false;
    };
    let is_hex = |part: &str, len: usize| {
        part.len() == len
            && part
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    };
    let is_id = |part: &str, len: usize| is_hex(part, len) && part.bytes().any(|b| b != b'0');
    is_hex(version, 2)
        && version != "ff"
        && is_id(trace_id, 32)
        && is_id(parent_id, 16)
        && is_hex(flags, 2)
}

fn is_tracestate(value: &str) -> bool {
    !value.is_empty()
        && !value.starts_with(' ')
        && !value.ends_with(' ')
        && value.bytes().all(|b| (0x20..0x7f).contains(&b))
}
