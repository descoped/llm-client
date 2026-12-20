use crate::error::LlmProviderError;

/// Caps one line in UTF-8 bytes, its terminator excluded; as large as an event, because vendors send
/// a whole event as one `data:` line (spec §3).
pub const MAX_SSE_LINE_BYTES: usize = 33_554_432;

/// Caps one event's data (its `data:` values joined with `\n`) in UTF-8 bytes; equal to the
/// unary body cap so a stream accepts every response that `dispatch` accepts (spec §3).
pub const MAX_SSE_EVENT_BYTES: usize = 33_554_432;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SseParseError {
    LineTooLong,
    EventTooLarge,
}

impl From<SseParseError> for LlmProviderError {
    fn from(err: SseParseError) -> Self {
        match err {
            SseParseError::LineTooLong => {
                LlmProviderError::parse("SSE line exceeded maximum length of 33,554,432 bytes")
            }
            SseParseError::EventTooLarge => {
                LlmProviderError::parse("SSE event data exceeded maximum size of 33,554,432 bytes")
            }
        }
    }
}

/// Incremental bounded WHATWG-subset SSE parser (`spec/v0.1.md` §3).
#[derive(Debug, Default)]
pub struct SseParser {
    line_buf: Vec<u8>,
    started: bool,
    event: Option<String>,
    data_lines: Vec<String>,
    /// UTF-8 bytes of `data_lines` joined with `\n`.
    data_bytes: usize,
}

impl SseParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed raw bytes and emit any completed `SseEvent`s.
    ///
    /// `MAX_SSE_LINE_BYTES` caps content bytes excluding the trailing `\r\n` or `\n` terminator.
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
                if let Some(ev) = self.process_line(&line)? {
                    events.push(ev);
                }
            } else {
                self.line_buf.push(b);
                // Allow one extra byte while it could still be the `\r` of a `\r\n` terminator.
                let over_limit = self.line_buf.len() > MAX_SSE_LINE_BYTES + 1
                    || (self.line_buf.len() == MAX_SSE_LINE_BYTES + 1
                        && self.line_buf.last() != Some(&b'\r'));
                if over_limit {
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
            if let Some(ev) = self.process_line(&line)? {
                events.push(ev);
            }
        }
        if let Some(ev) = self.flush_event() {
            events.push(ev);
        }
        Ok(events)
    }

    fn process_line(&mut self, line: &str) -> Result<Option<SseEvent>, SseParseError> {
        // A byte order mark is discarded at the very start of the stream, nowhere else (WHATWG).
        let line = if self.started {
            line
        } else {
            self.started = true;
            line.strip_prefix('\u{feff}').unwrap_or(line)
        };
        if line.is_empty() {
            return Ok(self.flush_event());
        }
        if line.starts_with(':') {
            return Ok(None);
        }
        let (field, raw_val) = match line.split_once(':') {
            Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };
        match field {
            "data" => {
                let separator = usize::from(!self.data_lines.is_empty());
                self.data_bytes += separator + raw_val.len();
                if self.data_bytes > MAX_SSE_EVENT_BYTES {
                    return Err(SseParseError::EventTooLarge);
                }
                self.data_lines.push(raw_val.to_string());
            }
            "event" => self.event = Some(raw_val.to_string()),
            _ => {}
        }
        Ok(None)
    }

    fn flush_event(&mut self) -> Option<SseEvent> {
        if self.data_lines.is_empty() && self.event.is_none() {
            return None;
        }
        let data = self.data_lines.join("\n");
        self.data_lines.clear();
        self.data_bytes = 0;
        let event = self.event.take();
        Some(SseEvent { event, data })
    }
}
