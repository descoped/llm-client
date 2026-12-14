use crate::error::{LlmProviderError, UpstreamTimeoutPhase};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt};

pub const MAX_SSE_LINE_BYTES: usize = 1_048_576;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

#[derive(Debug)]
pub enum SseParseError {
    LineTooLong,
    TimedOut,
    Io(String),
}

impl From<SseParseError> for LlmProviderError {
    fn from(err: SseParseError) -> Self {
        match err {
            SseParseError::LineTooLong => {
                LlmProviderError::parse("SSE line exceeded maximum length of 1,048,576 bytes")
            }
            SseParseError::TimedOut => LlmProviderError::UpstreamTimeout {
                phase: UpstreamTimeoutPhase::StreamIdle,
            },
            SseParseError::Io(detail) => LlmProviderError::http(detail),
        }
    }
}

/// Incremental bounded WHATWG-subset SSE parser (`spec/v0.1.md` §3).
#[derive(Debug, Default)]
pub struct SseParser {
    line_buf: Vec<u8>,
    event: Option<String>,
    data_lines: Vec<String>,
}

impl SseParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed raw bytes and emit any completed `SseEvent`s.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Result<Vec<SseEvent>, SseParseError> {
        let mut events = Vec::new();
        for &b in bytes {
            if b == b'\n' {
                if self.line_buf.last() == Some(&b'\r') {
                    self.line_buf.pop();
                }
                if self.line_buf.len() > MAX_SSE_LINE_BYTES {
                    return Err(SseParseError::LineTooLong);
                }
                let line = String::from_utf8_lossy(&self.line_buf).into_owned();
                self.line_buf.clear();
                if let Some(ev) = self.process_line(&line) {
                    events.push(ev);
                }
            } else {
                self.line_buf.push(b);
                if self.line_buf.len() > MAX_SSE_LINE_BYTES {
                    return Err(SseParseError::LineTooLong);
                }
            }
        }
        Ok(events)
    }

    /// Flush any buffered line and unterminated event at EOF.
    pub fn finish(&mut self) -> Result<Vec<SseEvent>, SseParseError> {
        let mut events = Vec::new();
        if !self.line_buf.is_empty() {
            if self.line_buf.last() == Some(&b'\r') {
                self.line_buf.pop();
            }
            if self.line_buf.len() > MAX_SSE_LINE_BYTES {
                return Err(SseParseError::LineTooLong);
            }
            let line = String::from_utf8_lossy(&self.line_buf).into_owned();
            self.line_buf.clear();
            if let Some(ev) = self.process_line(&line) {
                events.push(ev);
            }
        }
        if let Some(ev) = self.flush_event() {
            events.push(ev);
        }
        Ok(events)
    }

    fn process_line(&mut self, line: &str) -> Option<SseEvent> {
        if line.is_empty() {
            return self.flush_event();
        }
        if line.starts_with(':') {
            return None;
        }
        let (field, raw_val) = match line.split_once(':') {
            Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };
        match field {
            "data" => self.data_lines.push(raw_val.to_string()),
            "event" => self.event = Some(raw_val.to_string()),
            _ => {}
        }
        None
    }

    fn flush_event(&mut self) -> Option<SseEvent> {
        if self.data_lines.is_empty() && self.event.is_none() {
            return None;
        }
        let data = self.data_lines.join("\n");
        self.data_lines.clear();
        let event = self.event.take();
        Some(SseEvent { event, data })
    }
}

/// Reads all SSE events from an async buffered reader enforcing `MAX_SSE_LINE_BYTES`.
pub async fn read_next_sse_event<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    parser: &mut SseParser,
) -> Result<Option<SseEvent>, SseParseError> {
    let mut raw = Vec::new();
    loop {
        raw.clear();
        let limit = (MAX_SSE_LINE_BYTES + 2) as u64;
        let read = reader
            .take(limit)
            .read_until(b'\n', &mut raw)
            .await
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::TimedOut {
                    SseParseError::TimedOut
                } else {
                    SseParseError::Io(e.to_string())
                }
            })?;
        if read == 0 {
            let mut rem = parser.finish()?;
            return Ok(rem.pop());
        }
        let events = parser.push_bytes(&raw)?;
        if let Some(ev) = events.into_iter().next() {
            return Ok(Some(ev));
        }
    }
}
