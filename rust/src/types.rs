use crate::credential::ProviderCredential;
use crate::error::LlmProviderError;
use crate::profile::ProviderKind;
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeSet;

/// Refuses every key but `kind` on a unit variant of an internally tagged enum: the enum's
/// `deny_unknown_fields` does not reach its unit variants (spec §1.5).
pub(crate) fn no_fields<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<(), D::Error> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct NoFields {}
    NoFields::deserialize(deserializer).map(|_| ())
}

/// The largest value of a count a caller sets, the same in every language (`spec/v0.3.md` §2.4).
pub(crate) const MAX_COUNT: u32 = i32::MAX as u32;

/// The largest value of any other integer: the largest that every JSON reader holds exactly (RFC 8259 §6,
/// `spec/v0.3.md` §1.5).
pub(crate) const MAX_INTEGER: u64 = (1 << 53) - 1;

fn at_most<T: PartialOrd + std::fmt::Display, E: serde::de::Error>(n: T, max: T) -> Result<T, E> {
    if n > max {
        return Err(E::custom(format!("{n} is above {max}")));
    }
    Ok(n)
}

/// A count a caller sets: at most [`MAX_COUNT`].
fn count<'de, D: Deserializer<'de>>(d: D) -> Result<u32, D::Error> {
    at_most(u32::deserialize(d)?, MAX_COUNT)
}

/// An optional [`count`].
fn optional_count<'de, D: Deserializer<'de>>(d: D) -> Result<Option<u32>, D::Error> {
    let n: Option<u32> = Option::deserialize(d)?;
    n.map(|n| at_most(n, MAX_COUNT)).transpose()
}

/// Any other integer: at most [`MAX_INTEGER`].
pub(crate) fn integer<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    at_most(u64::deserialize(d)?, MAX_INTEGER)
}

/// An optional [`integer`].
pub(crate) fn optional_integer<'de, D: Deserializer<'de>>(d: D) -> Result<Option<u64>, D::Error> {
    let n: Option<u64> = Option::deserialize(d)?;
    n.map(|n| at_most(n, MAX_INTEGER)).transpose()
}

/// A `usage`, which has at least one count (`spec/v0.3.md` §1.5).
trait Usage: Default + PartialEq {
    fn has_count(&self) -> bool {
        *self != Self::default()
    }
}

impl Usage for TranscriptionUsage {}
impl Usage for ImageUsage {}
impl Usage for SpeechUsage {}

impl Usage for TokenUsage {
    fn has_count(&self) -> bool {
        self.counts() != Self::default()
    }
}

/// An optional `usage`; one without a count is refused.
fn optional_usage<'de, D, T>(d: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de> + Usage,
{
    match Option::<T>::deserialize(d)? {
        Some(usage) if !usage.has_count() => Err(D::Error::custom("usage must have a count")),
        usage => Ok(usage),
    }
}

/// The vectors of an [`EmbeddingResponse`]: a number too large for an `f32` is refused, not read as infinite.
fn vectors<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Vec<f32>>, D::Error> {
    let vectors: Vec<Vec<f32>> = Vec::deserialize(d)?;
    if vectors.iter().flatten().all(|value| value.is_finite()) {
        Ok(vectors)
    } else {
        Err(D::Error::custom(
            "a number of an embedding is not finite as binary32",
        ))
    }
}

/// A JSON Schema: a JSON object (`spec/v0.3.md` §2.4).
fn json_object<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Value, D::Error> {
    Map::deserialize(deserializer).map(Value::Object)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    System,
    User,
    Assistant,
}

closed_names!(Role, "role", {
    System => "system",
    User => "user",
    Assistant => "assistant",
});

object_form!("Message", {
    #[derive(Debug, Clone, PartialEq)]
    #[serde(deny_unknown_fields)]
    pub struct Message {
        pub role: Role,
        pub content: Vec<ContentBlock>,
    }
});

impl Message {
    pub fn system(text: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: vec![ContentBlock::text(text)],
        }
    }

    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: vec![ContentBlock::text(text)],
        }
    }

    pub fn assistant(text: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: vec![ContentBlock::text(text)],
        }
    }

    pub fn tool_result(tool_use_id: impl Into<String>, output: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: vec![ContentBlock::tool_result(tool_use_id, output)],
        }
    }

    pub fn tool_error(tool_use_id: impl Into<String>, error: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: vec![ContentBlock::tool_error(tool_use_id, error)],
        }
    }

    pub fn tool_results(blocks: Vec<ContentBlock>) -> Result<Self, LlmProviderError> {
        if blocks.is_empty() {
            return Err(LlmProviderError::configuration(
                "tool_results requires at least one ToolResult block",
            ));
        }
        for block in &blocks {
            match block {
                ContentBlock::ToolResult { .. } => {}
                ContentBlock::Text { .. }
                | ContentBlock::Image { .. }
                | ContentBlock::Document { .. }
                | ContentBlock::ToolUse { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::RedactedThinking { .. }
                | ContentBlock::ProviderTool { .. } => {
                    return Err(LlmProviderError::configuration(
                        "tool_results accepts only ToolResult blocks",
                    ));
                }
            }
        }
        Ok(Self {
            role: Role::User,
            content: blocks,
        })
    }
}

object_form!("MediaSource", {
    /// Where the bytes of an image or a document come from.
    #[derive(Debug, Clone, PartialEq, Eq)]
    #[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
    pub enum MediaSource {
        /// The bytes in standard base64 with padding (RFC 4648 §4), and their IANA media type.
        Base64 { media_type: String, data: String },
        /// A public address the provider fetches; the library never fetches it.
        Url { url: String },
    }
});

impl MediaSource {
    pub fn base64(media_type: impl Into<String>, data: impl Into<String>) -> Self {
        Self::Base64 {
            media_type: media_type.into(),
            data: data.into(),
        }
    }

    pub fn url(url: impl Into<String>) -> Self {
        Self::Url { url: url.into() }
    }
}

object_form!("ContentBlock", {
    #[derive(Debug, Clone, PartialEq)]
    #[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
    pub enum ContentBlock {
        Text {
            text: String,
            /// The sources a provider gives for this text.
            #[serde(
                default,
                skip_serializing_if = "Vec::is_empty",
                deserialize_with = "null_as_default"
            )]
            citations: Vec<Citation>,
            /// What OpenAI says the text is, as it names it: `commentary`, a remark on the way to the
            /// answer, or `final_answer`.
            #[serde(default, skip_serializing_if = "Option::is_none")]
            phase: Option<String>,
            /// Gemini's opaque signature of the text, which Google recommends to send back.
            #[serde(default, skip_serializing_if = "Option::is_none")]
            signature: Option<String>,
        },
        /// An image for the model to read, in a `user` message or a tool result.
        Image {
            source: MediaSource,
        },
        /// A PDF for the model to read, in a `user` message or a tool result.
        Document {
            source: MediaSource,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            filename: Option<String>,
        },
        ToolUse {
            id: String,
            name: String,
            input: Map<String, Value>,
            /// The provider's own mark of a call that belongs to its computer use, not to
            /// [`LlmRequest::tools`].
            #[serde(default, skip_serializing_if = "Option::is_none")]
            toolset: Option<String>,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            signature: Option<String>,
            /// OpenAI's namespace of a call to a tool that tool search loaded, which OpenAI requires
            /// back with the call.
            #[serde(default, skip_serializing_if = "Option::is_none")]
            namespace: Option<String>,
        },
        ToolResult {
            tool_use_id: String,
            output: String,
            is_error: bool,
            /// The [`ContentBlock::Image`] and [`ContentBlock::Document`] blocks the tool gave besides
            /// its text.
            #[serde(
                default,
                skip_serializing_if = "Vec::is_empty",
                deserialize_with = "deserialize_media"
            )]
            media: Vec<ContentBlock>,
            /// What the provider takes with a result in a form of its own, such as the open tabs of a
            /// browser or a confirmed safety check (`spec/v0.3.md` §7).
            #[serde(default, skip_serializing_if = "Option::is_none")]
            data: Option<Map<String, Value>>,
        },
        Thinking {
            text: String,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            signature: Option<String>,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            encrypted: Option<String>,
            /// Whose `signature` or `encrypted` it is; there whenever one of them is.
            #[serde(default, skip_serializing_if = "Option::is_none")]
            provider: Option<ProviderKind>,
        },
        RedactedThinking {
            data: String,
        },
        /// A piece of an answer in the provider's own JSON: what it did with a tool it runs itself, or a
        /// block that has no other kind here. Send it back unchanged; only the same provider reads it.
        ProviderTool {
            provider: ProviderKind,
            data: Map<String, Value>,
        },
    }
});

/// An optional field that is `null` counts as absent (spec §1.5).
pub(crate) fn null_as_default<'de, D, T>(d: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de> + Default,
{
    Ok(Option::deserialize(d)?.unwrap_or_default())
}

fn deserialize_media<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<ContentBlock>, D::Error> {
    let media: Vec<ContentBlock> = null_as_default(d)?;
    for block in &media {
        match block {
            ContentBlock::Image { .. } | ContentBlock::Document { .. } => {}
            ContentBlock::Text { .. }
            | ContentBlock::ToolUse { .. }
            | ContentBlock::ToolResult { .. }
            | ContentBlock::Thinking { .. }
            | ContentBlock::RedactedThinking { .. }
            | ContentBlock::ProviderTool { .. } => {
                return Err(D::Error::custom(
                    "the media of a tool result holds only image and document blocks",
                ));
            }
        }
    }
    Ok(media)
}

object_form!("Citation", {
    /// One source of a [`ContentBlock::Text`] in a response (`spec/v0.3.md` §2.4).
    #[derive(Debug, Clone, Default, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct Citation {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub url: Option<String>,
        /// The provider's id of the file that is the source, or of a file the model made.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub file_id: Option<String>,
        /// The container that holds the file, when it is there.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub container_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub title: Option<String>,
        /// Text of the source.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub cited_text: Option<String>,
        /// Page of the source, as the provider counts it.
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_integer"
        )]
        pub page: Option<u64>,
        /// Where the cited part of the block's text begins, counted in `char`s.
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_integer"
        )]
        pub start: Option<u64>,
        /// Where it ends, exclusive. `None`, as `start`, when the provider names no part.
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_integer"
        )]
        pub end: Option<u64>,
        /// Anthropic's opaque reference to the source, sent back with the block.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub encrypted: Option<String>,
    }
});

impl ContentBlock {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text {
            text: text.into(),
            citations: Vec::new(),
            phase: None,
            signature: None,
        }
    }

    pub fn image(source: MediaSource) -> Self {
        Self::Image { source }
    }

    pub fn document(source: MediaSource) -> Self {
        Self::Document {
            source,
            filename: None,
        }
    }

    pub fn document_with_filename(source: MediaSource, filename: impl Into<String>) -> Self {
        Self::Document {
            source,
            filename: Some(filename.into()),
        }
    }

    pub fn tool_result(tool_use_id: impl Into<String>, output: impl Into<String>) -> Self {
        Self::ToolResult {
            tool_use_id: tool_use_id.into(),
            output: output.into(),
            is_error: false,
            media: Vec::new(),
            data: None,
        }
    }

    /// A tool result with images or documents, such as a screenshot, after its text.
    pub fn tool_result_with_media(
        tool_use_id: impl Into<String>,
        output: impl Into<String>,
        media: Vec<ContentBlock>,
    ) -> Self {
        Self::ToolResult {
            tool_use_id: tool_use_id.into(),
            output: output.into(),
            is_error: false,
            media,
            data: None,
        }
    }

    /// A tool result with the provider's own `data`, such as a confirmed safety check, after its
    /// text and media.
    pub fn tool_result_with_data(
        tool_use_id: impl Into<String>,
        output: impl Into<String>,
        media: Vec<ContentBlock>,
        data: Map<String, Value>,
    ) -> Self {
        Self::ToolResult {
            tool_use_id: tool_use_id.into(),
            output: output.into(),
            is_error: false,
            media,
            data: Some(data),
        }
    }

    pub fn tool_error(tool_use_id: impl Into<String>, error: impl Into<String>) -> Self {
        Self::ToolResult {
            tool_use_id: tool_use_id.into(),
            output: error.into(),
            is_error: true,
            media: Vec::new(),
            data: None,
        }
    }
}

/// Borrowed view of a [`ContentBlock::ToolUse`] block returned by [`LlmResponse::tool_uses`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToolUseRef<'a> {
    pub id: &'a str,
    pub name: &'a str,
    pub input: &'a Map<String, Value>,
    /// Set for an action of the provider's computer use.
    pub toolset: Option<&'a str>,
    pub signature: Option<&'a str>,
    /// OpenAI's namespace of a call to a tool that tool search loaded.
    pub namespace: Option<&'a str>,
}

impl From<ToolUseRef<'_>> for String {
    fn from(call: ToolUseRef<'_>) -> Self {
        call.id.to_owned()
    }
}

impl From<&ToolUseRef<'_>> for String {
    fn from(call: &ToolUseRef<'_>) -> Self {
        call.id.to_owned()
    }
}

object_form!("ToolDefinition", {
    #[derive(Debug, Clone, PartialEq)]
    #[serde(deny_unknown_fields)]
    pub struct ToolDefinition {
        pub name: String,
        pub description: String,
        #[serde(deserialize_with = "json_object")]
        pub input_schema: Value,
        /// Whether the provider must hold the arguments to the schema (`spec/v0.3.md` §5.3). `None`
        /// leaves the choice to the adapter.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub strict: Option<bool>,
        /// `Some(true)` keeps the tool out of the model's context until a
        /// [`ProviderTool::ToolSearch`] finds it (`spec/v0.3.md` §2.4).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub defer_loading: Option<bool>,
    }
});

impl ToolDefinition {
    /// A tool that leaves `strict` to the adapter.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        input_schema: Value,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            input_schema,
            strict: None,
            defer_loading: None,
        }
    }

    /// Chooses whether the provider must hold the arguments to the schema.
    #[must_use]
    pub fn with_strict(mut self, strict: bool) -> Self {
        self.strict = Some(strict);
        self
    }
}

object_form!("ProviderTool", {
    /// A tool the provider runs itself (`spec/v0.3.md` §2.4).
    #[derive(Debug, Clone, PartialEq, Eq)]
    #[serde(tag = "kind", rename_all = "snake_case")]
    pub enum ProviderTool {
        /// The model searches the web.
        WebSearch(WebSearch),
        /// The model reads pages by their address.
        WebFetch(WebFetch),
        /// The model writes code and the provider runs it.
        CodeExecution(CodeExecution),
        /// The model searches files the caller has given the provider.
        FileSearch(FileSearch),
        /// The provider connects to remote MCP servers and calls their tools itself.
        Mcp(Mcp),
        /// The model searches the deferred tools and MCP servers and loads the ones it needs.
        ToolSearch(ToolSearch),
    }
});

impl ProviderTool {
    /// A web search without options.
    pub fn web_search() -> Self {
        Self::WebSearch(WebSearch::default())
    }

    /// A web fetch without options.
    pub fn web_fetch() -> Self {
        Self::WebFetch(WebFetch::default())
    }

    /// Code execution in a container of its own.
    pub fn code_execution() -> Self {
        Self::CodeExecution(CodeExecution::default())
    }

    /// A search of the files in `stores`, without options.
    pub fn file_search(stores: Vec<String>) -> Self {
        Self::FileSearch(FileSearch {
            stores,
            max_results: None,
            filter: None,
        })
    }

    /// A search of the deferred tools and MCP servers.
    pub fn tool_search() -> Self {
        Self::ToolSearch(ToolSearch {})
    }

    /// The MCP servers in `servers`.
    pub fn mcp(servers: Vec<McpServer>) -> Self {
        Self::Mcp(Mcp { servers })
    }

    /// The capability a chat must advertise to take this tool.
    pub fn capability(&self) -> ChatCapability {
        match self {
            Self::WebSearch(_) => ChatCapability::WebSearch,
            Self::WebFetch(_) => ChatCapability::WebFetch,
            Self::CodeExecution(_) => ChatCapability::CodeExecution,
            Self::FileSearch(_) => ChatCapability::FileSearch,
            Self::Mcp(_) => ChatCapability::Mcp,
            Self::ToolSearch(_) => ChatCapability::ToolSearch,
        }
    }
}

object_form!("WebSearch", {
    /// Options of [`ProviderTool::WebSearch`]. A provider refuses one it has no field for.
    #[derive(Debug, Clone, Default, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct WebSearch {
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_count"
        )]
        pub max_uses: Option<u32>,
        /// Only these domains. Not together with `blocked_domains`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub allowed_domains: Option<Vec<String>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub blocked_domains: Option<Vec<String>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub user_location: Option<UserLocation>,
        /// Only pages of this time. Only the Gemini API takes it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub time_range: Option<TimeRange>,
    }
});

object_form!("WebFetch", {
    /// Options of [`ProviderTool::WebFetch`]. A provider refuses one it has no field for.
    #[derive(Debug, Clone, Default, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct WebFetch {
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_count"
        )]
        pub max_uses: Option<u32>,
        /// Only these domains. Not together with `blocked_domains`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub allowed_domains: Option<Vec<String>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub blocked_domains: Option<Vec<String>>,
        /// Most tokens of a page the model gets to read.
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_count"
        )]
        pub max_content_tokens: Option<u32>,
    }
});

object_form!("CodeExecution", {
    /// Options of [`ProviderTool::CodeExecution`]. A provider refuses one it has no field for.
    #[derive(Debug, Clone, Default, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct CodeExecution {
        /// The id of an earlier container, whose files are still there: [`LlmResponse::container_id`].
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub container: Option<String>,
    }
});

object_form!("FileSearch", {
    /// Where [`ProviderTool::FileSearch`] searches, and its options.
    #[derive(Debug, Clone, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct FileSearch {
        /// The provider's ids or names of the places that hold the files.
        pub stores: Vec<String>,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_count"
        )]
        pub max_results: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub filter: Option<FileFilter>,
    }
});

object_form!("Mcp", {
    /// The servers of [`ProviderTool::Mcp`].
    #[derive(Debug, Clone, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct Mcp {
        pub servers: Vec<McpServer>,
    }
});

object_form!("McpServer", {
    /// One remote MCP server the provider reaches over HTTPS (`spec/v0.3.md` §2.4).
    ///
    /// `authorization` is a secret: it prints as `<redacted:oauth_bearer>` and is never part of the
    /// JSON form, so the `request_digest` and a cassette do not hold it, and decoding refuses the key.
    /// Two servers that differ only in their token compare equal, as their digests do.
    #[derive(Debug, Clone)]
    #[serde(deny_unknown_fields)]
    pub struct McpServer {
        /// The caller's name for the server, unique in the request.
        pub name: String,
        /// The server's absolute `https://` URL.
        pub url: String,
        /// The OAuth access token the server takes, of kind `oauth_bearer`.
        #[serde(skip)]
        pub authorization: Option<ProviderCredential>,
        /// The only tools of the server the model may call; all when absent.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub allowed_tools: Option<Vec<String>>,
        /// `Some(true)` keeps the server's tools out of the model's context until a
        /// [`ProviderTool::ToolSearch`] finds them.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub defer_loading: Option<bool>,
    }
});

impl McpServer {
    /// A server without a token, whose tools the model may all call.
    pub fn new(name: impl Into<String>, url: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            url: url.into(),
            authorization: None,
            allowed_tools: None,
            defer_loading: None,
        }
    }
}

impl PartialEq for McpServer {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.url == other.url
            && self.allowed_tools == other.allowed_tools
            && self.defer_loading == other.defer_loading
            && self.authorization.is_some() == other.authorization.is_some()
    }
}

impl Eq for McpServer {}

object_form!("ToolSearch", {
    /// [`ProviderTool::ToolSearch`], which has no options.
    #[derive(Debug, Clone, Default, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct ToolSearch {}
});

/// Limits the files of a [`FileSearch`], in the provider's own form.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FileFilter {
    /// Gemini's filter expression.
    Expression(String),
    /// OpenAI's filter object.
    Object(Map<String, Value>),
}

impl From<FileFilter> for Value {
    fn from(filter: FileFilter) -> Self {
        match filter {
            FileFilter::Expression(text) => Value::String(text),
            FileFilter::Object(object) => Value::Object(object),
        }
    }
}

object_form!("ComputerUse", {
    /// Gives the model the provider's own actions on a screen (`spec/v0.3.md` §7). The caller carries
    /// them out.
    #[derive(Debug, Clone, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct ComputerUse {
        pub environment: ComputerEnvironment,
        /// Actions the model may not take, by the provider's own names.
        #[serde(
            default,
            skip_serializing_if = "Vec::is_empty",
            deserialize_with = "null_as_default"
        )]
        pub excluded_actions: Vec<String>,
    }
});

impl ComputerUse {
    pub fn new(environment: ComputerEnvironment) -> Self {
        Self {
            environment,
            excluded_actions: Vec::new(),
        }
    }
}

/// The screen the caller has for the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputerEnvironment {
    Browser,
    Mobile,
    Desktop,
}

closed_names!(ComputerEnvironment, "computer environment", {
    Browser => "browser",
    Mobile => "mobile",
    Desktop => "desktop",
});

object_form!("UserLocation", {
    /// An approximate place to search from.
    #[derive(Debug, Clone, Default, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct UserLocation {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub city: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub region: Option<String>,
        /// ISO 3166-1 alpha-2 code.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub country: Option<String>,
        /// IANA time zone name.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub timezone: Option<String>,
    }
});

object_form!("TimeRange", {
    /// The time a web search is limited to: from `start` on and before `end`, each an RFC 3339 date and
    /// time with its offset, such as `2026-12-01T00:00:00Z`.
    #[derive(Debug, Clone, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct TimeRange {
        pub start: String,
        pub end: String,
    }
});

object_form!("ToolChoice", {
    #[derive(Debug, Clone, PartialEq, Eq)]
    #[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
    pub enum ToolChoice {
        #[serde(deserialize_with = "no_fields")]
        Auto,
        #[serde(deserialize_with = "no_fields")]
        None,
        #[serde(deserialize_with = "no_fields")]
        Required,
        Tool {
            name: String,
        },
    }
});

object_form!("ResponseFormat", {
    #[derive(Debug, Clone, PartialEq)]
    #[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
    pub enum ResponseFormat {
        #[serde(deserialize_with = "no_fields")]
        Auto,
        JsonSchema {
            name: String,
            #[serde(deserialize_with = "json_object")]
            schema: Value,
        },
    }
});

// `object_form!` takes no `#[default]`, the mark of a derived one.
#[allow(clippy::derivable_impls)]
impl Default for ResponseFormat {
    fn default() -> Self {
        Self::Auto
    }
}

object_form!("Sampling", {
    #[derive(Debug, Clone, PartialEq, Default)]
    #[serde(deny_unknown_fields)]
    pub struct Sampling {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub temperature: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub top_p: Option<f64>,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_count"
        )]
        pub top_k: Option<u32>,
    }
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

closed_names!(ReasoningEffort, "reasoning effort", {
    None => "none",
    Minimal => "minimal",
    Low => "low",
    Medium => "medium",
    High => "high",
    Xhigh => "xhigh",
    Max => "max",
});

object_form!("LlmRequest", {
    #[derive(Debug, Clone, PartialEq)]
    #[serde(deny_unknown_fields)]
    pub struct LlmRequest {
        pub model: String,
        pub messages: Vec<Message>,
        #[serde(deserialize_with = "count")]
        pub max_tokens: u32,
        #[serde(default, deserialize_with = "null_as_default")]
        pub tools: Vec<ToolDefinition>,
        /// Tools the provider runs itself; omitted from the JSON form when empty.
        #[serde(
            default,
            skip_serializing_if = "Vec::is_empty",
            deserialize_with = "null_as_default"
        )]
        pub provider_tools: Vec<ProviderTool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub computer_use: Option<ComputerUse>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub tool_choice: Option<ToolChoice>,
        #[serde(default, deserialize_with = "null_as_default")]
        pub response_format: ResponseFormat,
        #[serde(default, deserialize_with = "null_as_default")]
        pub sampling: Sampling,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub reasoning: Option<ReasoningEffort>,
        /// Ask the provider to cache the prompt (`spec/v0.3.md` §7); omitted from the JSON form when `false`.
        #[serde(
            default,
            skip_serializing_if = "std::ops::Not::not",
            deserialize_with = "null_as_default"
        )]
        pub prompt_caching: bool,
        /// Settings of the provider that the request has no field for, by its own names (`spec/v0.3.md` §7).
        #[serde(
            default,
            skip_serializing_if = "Map::is_empty",
            deserialize_with = "null_as_default"
        )]
        pub provider_options: Map<String, Value>,
    }
});

impl LlmRequest {
    pub fn new(model: impl Into<String>, messages: Vec<Message>, max_tokens: u32) -> Self {
        Self {
            model: model.into(),
            messages,
            max_tokens,
            tools: Vec::new(),
            provider_tools: Vec::new(),
            computer_use: None,
            tool_choice: None,
            response_format: ResponseFormat::Auto,
            sampling: Sampling::default(),
            reasoning: None,
            prompt_caching: false,
            provider_options: Map::new(),
        }
    }

    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = tools;
        self
    }

    pub fn with_provider_tools(mut self, provider_tools: Vec<ProviderTool>) -> Self {
        self.provider_tools = provider_tools;
        self
    }

    pub fn with_computer_use(mut self, computer_use: ComputerUse) -> Self {
        self.computer_use = Some(computer_use);
        self
    }

    pub fn with_tool_choice(mut self, tool_choice: ToolChoice) -> Self {
        self.tool_choice = Some(tool_choice);
        self
    }

    pub fn with_response_format(mut self, response_format: ResponseFormat) -> Self {
        self.response_format = response_format;
        self
    }

    pub fn with_sampling(mut self, sampling: Sampling) -> Self {
        self.sampling = sampling;
        self
    }

    pub fn with_reasoning(mut self, reasoning: ReasoningEffort) -> Self {
        self.reasoning = Some(reasoning);
        self
    }

    pub fn with_prompt_caching(mut self, enabled: bool) -> Self {
        self.prompt_caching = enabled;
        self
    }

    /// Adds settings of the provider that the request has no field for. They cannot replace a field.
    #[must_use]
    pub fn with_provider_options(mut self, options: Map<String, Value>) -> Self {
        self.provider_options = options;
        self
    }
}

object_form!("SafetyCategory", {
    #[derive(Debug, Clone, PartialEq, Eq)]
    #[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
    pub enum SafetyCategory {
        #[serde(deserialize_with = "no_fields")]
        Safety,
        #[serde(deserialize_with = "no_fields")]
        Recitation,
        #[serde(deserialize_with = "no_fields")]
        Blocklist,
        #[serde(deserialize_with = "no_fields")]
        ProhibitedContent,
        #[serde(deserialize_with = "no_fields")]
        SensitivePii,
        #[serde(deserialize_with = "no_fields")]
        Cyber,
        #[serde(deserialize_with = "no_fields")]
        Bio,
        #[serde(deserialize_with = "no_fields")]
        FrontierLlm,
        #[serde(deserialize_with = "no_fields")]
        GeneralHarms,
        Other {
            reason: String,
        },
    }
});

object_form!("FinishReason", {
    #[derive(Debug, Clone, PartialEq, Eq)]
    #[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
    pub enum FinishReason {
        #[serde(deserialize_with = "no_fields")]
        EndTurn,
        #[serde(deserialize_with = "no_fields")]
        MaxTokens,
        #[serde(deserialize_with = "no_fields")]
        StopSequence,
        #[serde(deserialize_with = "no_fields")]
        ToolUse,
        /// The provider stopped in the middle of its own tool calls. Send the answer back as the last
        /// message to continue it.
        #[serde(deserialize_with = "no_fields")]
        Paused,
        /// The provider says that the output broke the form it had to have: the schema of the request, or that
        /// of a tool call. Discard the answer and run none of its tool calls (`spec/v0.3.md` §2.4).
        #[serde(deserialize_with = "no_fields")]
        MalformedOutput,
        Filtered {
            reason: SafetyCategory,
        },
    }
});

object_form!("TokenUsage", {
    /// What the provider counted for one call; a count it does not report is `None`, never 0 (`spec/v0.3.md` §2.4).
    #[derive(Debug, Clone, PartialEq, Eq, Default)]
    #[serde(deny_unknown_fields)]
    pub struct TokenUsage {
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_integer"
        )]
        pub input_tokens: Option<u64>,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_integer"
        )]
        pub output_tokens: Option<u64>,
        /// The part of `input_tokens` read from the provider's cache.
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_integer"
        )]
        pub cached_tokens: Option<u64>,
        /// The part of `input_tokens` written to the provider's cache, which `cached_tokens` does not include.
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_integer"
        )]
        pub cache_write_tokens: Option<u64>,
        /// Searches the provider reports.
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_integer"
        )]
        pub web_search_requests: Option<u64>,
        /// What else the provider's usage says, as received, by the provider's own names. Empty when there is nothing,
        /// and always in the events of an observer or a limiter.
        #[serde(
            default,
            deserialize_with = "null_as_default",
            skip_serializing_if = "Map::is_empty"
        )]
        pub vendor: Map<String, Value>,
    }
});

impl TokenUsage {
    /// The counts without the `vendor`, as an observer and a limiter get them (spec §6.5).
    pub(crate) fn counts(&self) -> Self {
        Self {
            vendor: Map::new(),
            ..*self
        }
    }
}

object_form!("UpstreamRoute", {
    #[derive(Debug, Clone, PartialEq, Eq, Default)]
    #[serde(deny_unknown_fields)]
    pub struct UpstreamRoute {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub settled_cost_usd: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub provider_receipt: Option<String>,
    }
});

object_form!("EmbeddingRequest", {
    /// Texts to turn into vectors with `Embedder::embed` (`spec/v0.3.md` §7.2).
    #[derive(Debug, Clone, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct EmbeddingRequest {
        pub model: String,
        /// The texts, one vector each. Nothing is split: the provider limits how many one call takes.
        pub inputs: Vec<String>,
        /// Length of the vectors, for a model that can shorten them.
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_count"
        )]
        pub dimensions: Option<u32>,
        /// What the texts are for, in the provider's own words (Gemini `RETRIEVAL_QUERY`, Cohere through
        /// OpenRouter `search_query`). Refused by providers without a field for it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub input_type: Option<String>,
        /// Settings of the provider that the request has no field for, by its own names (`spec/v0.3.md` §7).
        #[serde(
            default,
            skip_serializing_if = "Map::is_empty",
            deserialize_with = "null_as_default"
        )]
        pub provider_options: Map<String, Value>,
    }
});

impl EmbeddingRequest {
    pub fn new(
        model: impl Into<String>,
        inputs: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        Self {
            model: model.into(),
            inputs: inputs.into_iter().map(Into::into).collect(),
            dimensions: None,
            input_type: None,
            provider_options: Map::new(),
        }
    }

    #[must_use]
    pub fn with_dimensions(mut self, dimensions: u32) -> Self {
        self.dimensions = Some(dimensions);
        self
    }

    #[must_use]
    pub fn with_input_type(mut self, input_type: impl Into<String>) -> Self {
        self.input_type = Some(input_type.into());
        self
    }

    /// Adds settings of the provider that the request has no field for. They cannot replace a field.
    #[must_use]
    pub fn with_provider_options(mut self, options: Map<String, Value>) -> Self {
        self.provider_options = options;
        self
    }
}

object_form!("EmbeddingUsage", {
    /// What the provider counted for one `embed` call.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct EmbeddingUsage {
        #[serde(deserialize_with = "integer")]
        pub input_tokens: u64,
    }
});

impl From<EmbeddingUsage> for TokenUsage {
    fn from(usage: EmbeddingUsage) -> Self {
        Self {
            input_tokens: Some(usage.input_tokens),
            ..Self::default()
        }
    }
}

object_form!("EmbeddingResponse", {
    #[derive(Debug, Clone, PartialEq)]
    #[serde(deny_unknown_fields)]
    pub struct EmbeddingResponse {
        /// One vector per text: `embeddings[i]` belongs to `inputs[i]`.
        #[serde(deserialize_with = "vectors")]
        pub embeddings: Vec<Vec<f32>>,
        /// The model the provider names in its answer; `None` when it names none.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub model: Option<String>,
        /// `None` when the provider reports no count.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub usage: Option<EmbeddingUsage>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub upstream_route: Option<UpstreamRoute>,
    }
});

// serde hands the field by reference.
#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_false(value: &bool) -> bool {
    !value
}

object_form!("TranscriptionRequest", {
    /// A recording to turn into text with `Transcriber::transcribe` (`spec/v0.3.md` §7.3).
    #[derive(Debug, Clone, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct TranscriptionRequest {
        pub model: String,
        /// The recording: base64 data of an `audio/*` type, or a URL where the provider fetches one.
        pub audio: MediaSource,
        /// The languages that may be spoken, as the provider names them (`en`). Most providers take one.
        #[serde(
            default,
            deserialize_with = "null_as_default",
            skip_serializing_if = "Vec::is_empty"
        )]
        pub languages: Vec<String>,
        /// Names and terms to expect.
        #[serde(
            default,
            deserialize_with = "null_as_default",
            skip_serializing_if = "Vec::is_empty"
        )]
        pub vocabulary: Vec<String>,
        /// What the recording is about, in plain text.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub prompt: Option<String>,
        /// Asks for the start and end of every word.
        #[serde(
            default,
            deserialize_with = "null_as_default",
            skip_serializing_if = "is_false"
        )]
        pub word_timestamps: bool,
        /// Asks who says what.
        #[serde(
            default,
            deserialize_with = "null_as_default",
            skip_serializing_if = "is_false"
        )]
        pub speakers: bool,
        /// Settings of the provider that the request has no field for, by its own names (`spec/v0.3.md` §7).
        #[serde(
            default,
            skip_serializing_if = "Map::is_empty",
            deserialize_with = "null_as_default"
        )]
        pub provider_options: Map<String, Value>,
    }
});

impl TranscriptionRequest {
    pub fn new(model: impl Into<String>, audio: MediaSource) -> Self {
        Self {
            model: model.into(),
            audio,
            languages: Vec::new(),
            vocabulary: Vec::new(),
            prompt: None,
            word_timestamps: false,
            speakers: false,
            provider_options: Map::new(),
        }
    }

    #[must_use]
    pub fn with_languages(
        mut self,
        languages: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.languages = languages.into_iter().map(Into::into).collect();
        self
    }

    #[must_use]
    pub fn with_vocabulary(
        mut self,
        vocabulary: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.vocabulary = vocabulary.into_iter().map(Into::into).collect();
        self
    }

    #[must_use]
    pub fn with_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.prompt = Some(prompt.into());
        self
    }

    #[must_use]
    pub fn with_word_timestamps(mut self) -> Self {
        self.word_timestamps = true;
        self
    }

    #[must_use]
    pub fn with_speakers(mut self) -> Self {
        self.speakers = true;
        self
    }

    /// Adds settings of the provider that the request has no field for. They cannot replace a field.
    #[must_use]
    pub fn with_provider_options(mut self, options: Map<String, Value>) -> Self {
        self.provider_options = options;
        self
    }
}

object_form!("TranscriptSegment", {
    /// A part of a transcript, as the provider divides it. Times are seconds from the start.
    #[derive(Debug, Clone, PartialEq)]
    #[serde(deny_unknown_fields)]
    pub struct TranscriptSegment {
        pub text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub start: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub end: Option<f64>,
        /// The provider's label for who speaks.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub speaker: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub language: Option<String>,
    }
});

object_form!("TranscriptWord", {
    /// One word and when it is said, in seconds from the start of the recording.
    #[derive(Debug, Clone, PartialEq)]
    #[serde(deny_unknown_fields)]
    pub struct TranscriptWord {
        pub text: String,
        pub start: f64,
        pub end: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub speaker: Option<String>,
    }
});

object_form!("TranscriptionUsage", {
    /// What the provider counted for one `transcribe` call, in seconds or in tokens.
    #[derive(Debug, Clone, Copy, Default, PartialEq)]
    #[serde(deny_unknown_fields)]
    pub struct TranscriptionUsage {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub audio_seconds: Option<f64>,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_integer"
        )]
        pub input_tokens: Option<u64>,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_integer"
        )]
        pub output_tokens: Option<u64>,
    }
});

impl TranscriptionUsage {
    /// The token counts; `None` when the provider reports none.
    pub(crate) fn tokens(self) -> Option<TokenUsage> {
        token_usage(self.input_tokens, self.output_tokens)
    }
}

fn token_usage(input_tokens: Option<u64>, output_tokens: Option<u64>) -> Option<TokenUsage> {
    (input_tokens.is_some() || output_tokens.is_some()).then(|| TokenUsage {
        input_tokens,
        output_tokens,
        ..TokenUsage::default()
    })
}

object_form!("TranscriptionResponse", {
    #[derive(Debug, Clone, Default, PartialEq)]
    #[serde(deny_unknown_fields)]
    pub struct TranscriptionResponse {
        /// The whole transcript; empty when nothing is said.
        pub text: String,
        /// The languages the provider found, as it names them.
        #[serde(default, deserialize_with = "null_as_default")]
        pub languages: Vec<String>,
        /// The parts the provider divides the transcript into; empty when it gives none.
        #[serde(default, deserialize_with = "null_as_default")]
        pub segments: Vec<TranscriptSegment>,
        /// The words with their times; empty when none were asked for or given.
        #[serde(default, deserialize_with = "null_as_default")]
        pub words: Vec<TranscriptWord>,
        /// The model the provider names in its answer; `None` when it names none.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub model: Option<String>,
        /// `None` when the provider reports no count.
        #[serde(
            default,
            deserialize_with = "optional_usage",
            skip_serializing_if = "Option::is_none"
        )]
        pub usage: Option<TranscriptionUsage>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub upstream_route: Option<UpstreamRoute>,
    }
});

object_form!("ImageSize", {
    /// The size of an image in pixels.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct ImageSize {
        #[serde(deserialize_with = "count")]
        pub width: u32,
        #[serde(deserialize_with = "count")]
        pub height: u32,
    }
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageBackground {
    Opaque,
    Transparent,
}

closed_names!(ImageBackground, "image background", {
    Opaque => "opaque",
    Transparent => "transparent",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageFormat {
    Png,
    Jpeg,
    Webp,
}

closed_names!(ImageFormat, "image format", {
    Png => "png",
    Jpeg => "jpeg",
    Webp => "webp",
});

object_form!("ImageRequest", {
    /// An image to make or to change with `ImageGenerator::generate_image` (`spec/v0.3.md` §7.4).
    #[derive(Debug, Clone, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct ImageRequest {
        pub model: String,
        /// What the image shows, or what to change.
        pub prompt: String,
        /// Images to edit or to work from.
        #[serde(
            default,
            deserialize_with = "null_as_default",
            skip_serializing_if = "Vec::is_empty"
        )]
        pub images: Vec<MediaSource>,
        /// The size in pixels. Gemini takes `aspect_ratio` and `resolution` instead.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub size: Option<ImageSize>,
        /// The shape, such as `16:9`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub aspect_ratio: Option<String>,
        /// The size class that goes with a shape, such as `2K`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub resolution: Option<String>,
        /// In the provider's own words, such as `low` or `high`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub quality: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub background: Option<ImageBackground>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub output_format: Option<ImageFormat>,
        /// How many images to make; the provider decides when it is left out.
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_count"
        )]
        pub count: Option<u32>,
        /// Asks for the same image again, where the server honours it. At most 2^53 − 1.
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_integer"
        )]
        pub seed: Option<u64>,
        /// Settings of the provider that the request has no field for, by its own names (`spec/v0.3.md` §7).
        #[serde(
            default,
            skip_serializing_if = "Map::is_empty",
            deserialize_with = "null_as_default"
        )]
        pub provider_options: Map<String, Value>,
    }
});

impl ImageRequest {
    pub fn new(model: impl Into<String>, prompt: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            prompt: prompt.into(),
            images: Vec::new(),
            size: None,
            aspect_ratio: None,
            resolution: None,
            quality: None,
            background: None,
            output_format: None,
            count: None,
            seed: None,
            provider_options: Map::new(),
        }
    }

    #[must_use]
    pub fn with_images(mut self, images: impl IntoIterator<Item = MediaSource>) -> Self {
        self.images = images.into_iter().collect();
        self
    }

    #[must_use]
    pub fn with_size(mut self, width: u32, height: u32) -> Self {
        self.size = Some(ImageSize { width, height });
        self
    }

    #[must_use]
    pub fn with_aspect_ratio(mut self, aspect_ratio: impl Into<String>) -> Self {
        self.aspect_ratio = Some(aspect_ratio.into());
        self
    }

    #[must_use]
    pub fn with_resolution(mut self, resolution: impl Into<String>) -> Self {
        self.resolution = Some(resolution.into());
        self
    }

    #[must_use]
    pub fn with_quality(mut self, quality: impl Into<String>) -> Self {
        self.quality = Some(quality.into());
        self
    }

    #[must_use]
    pub fn with_background(mut self, background: ImageBackground) -> Self {
        self.background = Some(background);
        self
    }

    #[must_use]
    pub fn with_output_format(mut self, output_format: ImageFormat) -> Self {
        self.output_format = Some(output_format);
        self
    }

    #[must_use]
    pub fn with_count(mut self, count: u32) -> Self {
        self.count = Some(count);
        self
    }

    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Adds settings of the provider that the request has no field for. They cannot replace a field.
    #[must_use]
    pub fn with_provider_options(mut self, options: Map<String, Value>) -> Self {
        self.provider_options = options;
        self
    }
}

object_form!("GeneratedImage", {
    /// One image: the bytes of a file. Its JSON form has them as base64.
    #[derive(Clone, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct GeneratedImage {
        pub media_type: String,
        #[serde(with = "base64_bytes")]
        pub data: Vec<u8>,
    }
});

impl std::fmt::Debug for GeneratedImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeneratedImage")
            .field("media_type", &self.media_type)
            .field("data", &format_args!("<{} bytes>", self.data.len()))
            .finish()
    }
}

mod base64_bytes {
    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use serde::{Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(data: &[u8], to: S) -> Result<S::Ok, S::Error> {
        to.serialize_str(&STANDARD.encode(data))
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(from: D) -> Result<Vec<u8>, D::Error> {
        let text = String::deserialize(from)?;
        STANDARD.decode(text).map_err(serde::de::Error::custom)
    }
}

object_form!("ImageUsage", {
    /// What the provider counted for one `generate_image` call.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct ImageUsage {
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_integer"
        )]
        pub input_tokens: Option<u64>,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_integer"
        )]
        pub output_tokens: Option<u64>,
    }
});

impl ImageUsage {
    /// The token counts; `None` when the provider reports none.
    pub(crate) fn tokens(self) -> Option<TokenUsage> {
        token_usage(self.input_tokens, self.output_tokens)
    }
}

object_form!("ImageResponse", {
    #[derive(Debug, Clone, Default, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct ImageResponse {
        /// Never empty. A provider may make fewer than `count`.
        pub images: Vec<GeneratedImage>,
        /// The model the provider names in its answer; `None` when it names none.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub model: Option<String>,
        /// `None` when the provider reports no count.
        #[serde(
            default,
            deserialize_with = "optional_usage",
            skip_serializing_if = "Option::is_none"
        )]
        pub usage: Option<ImageUsage>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub upstream_route: Option<UpstreamRoute>,
    }
});

/// The audio format of a [`SpeechRequest`] (`spec/v0.3.md` §7.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeechFormat {
    Wav,
    /// 16-bit samples without a header.
    Pcm,
    Mp3,
    /// Opus in an Ogg container.
    Opus,
    Aac,
    Flac,
}

closed_names!(SpeechFormat, "speech format", {
    Wav => "wav",
    Pcm => "pcm",
    Mp3 => "mp3",
    Opus => "opus",
    Aac => "aac",
    Flac => "flac",
});

impl SpeechFormat {
    /// The media type of the format, for an answer that does not state one.
    pub(crate) fn media_type(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::Pcm => "audio/pcm",
            Self::Mp3 => "audio/mpeg",
            Self::Opus => "audio/ogg",
            Self::Aac => "audio/aac",
            Self::Flac => "audio/flac",
        }
    }
}

object_form!("SpeechRequest", {
    /// A text to read aloud with `SpeechGenerator::generate_speech` (`spec/v0.3.md` §7.5).
    #[derive(Debug, Clone, PartialEq)]
    #[serde(deny_unknown_fields)]
    pub struct SpeechRequest {
        pub model: String,
        /// The text to read.
        pub input: String,
        /// Required: the providers' defaults differ.
        pub format: SpeechFormat,
        /// The provider's name for a voice.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub voice: Option<String>,
        /// How to speak: tone, pace, accent.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub instructions: Option<String>,
        /// How fast, `1.0` being the model's own pace.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub speed: Option<f64>,
        /// Settings of the provider that the request has no field for, by its own names (`spec/v0.3.md` §7).
        #[serde(
            default,
            skip_serializing_if = "Map::is_empty",
            deserialize_with = "null_as_default"
        )]
        pub provider_options: Map<String, Value>,
    }
});

impl SpeechRequest {
    pub fn new(model: impl Into<String>, input: impl Into<String>, format: SpeechFormat) -> Self {
        Self {
            model: model.into(),
            input: input.into(),
            format,
            voice: None,
            instructions: None,
            speed: None,
            provider_options: Map::new(),
        }
    }

    #[must_use]
    pub fn with_voice(mut self, voice: impl Into<String>) -> Self {
        self.voice = Some(voice.into());
        self
    }

    #[must_use]
    pub fn with_instructions(mut self, instructions: impl Into<String>) -> Self {
        self.instructions = Some(instructions.into());
        self
    }

    #[must_use]
    pub fn with_speed(mut self, speed: f64) -> Self {
        self.speed = Some(speed);
        self
    }

    /// Adds settings of the provider that the request has no field for. They cannot replace a field.
    #[must_use]
    pub fn with_provider_options(mut self, options: Map<String, Value>) -> Self {
        self.provider_options = options;
        self
    }
}

object_form!("SpeechUsage", {
    /// What the provider counted for one `generate_speech` call.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct SpeechUsage {
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_integer"
        )]
        pub input_tokens: Option<u64>,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_integer"
        )]
        pub output_tokens: Option<u64>,
    }
});

impl SpeechUsage {
    /// The token counts; `None` when the provider reports none.
    pub(crate) fn tokens(self) -> Option<TokenUsage> {
        token_usage(self.input_tokens, self.output_tokens)
    }
}

object_form!("SpeechResponse", {
    /// The audio of a text read aloud. Its JSON form has the bytes as base64.
    #[derive(Clone, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct SpeechResponse {
        /// Never empty.
        #[serde(with = "base64_bytes")]
        pub audio: Vec<u8>,
        /// As the provider states it, with its parameters, such as `audio/pcm;rate=24000`.
        pub media_type: String,
        /// The model the provider names in its answer; `None` when it names none.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub model: Option<String>,
        /// `None` when the provider reports no count.
        #[serde(
            default,
            deserialize_with = "optional_usage",
            skip_serializing_if = "Option::is_none"
        )]
        pub usage: Option<SpeechUsage>,
    }
});

impl std::fmt::Debug for SpeechResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpeechResponse")
            .field("audio", &format_args!("<{} bytes>", self.audio.len()))
            .field("media_type", &self.media_type)
            .field("model", &self.model)
            .field("usage", &self.usage)
            .finish()
    }
}

object_form!("SpeechChunk", {
    /// A chunk of `SpeechGenerator::generate_speech_stream` (`spec/v0.3.md` §7.5). Its JSON form has the
    /// bytes as base64.
    #[derive(Clone, PartialEq, Eq)]
    #[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
    pub enum SpeechChunk {
        /// A piece of the audio, never empty; the pieces joined in order are the audio.
        Audio {
            #[serde(with = "base64_bytes")]
            data: Vec<u8>,
            /// As the provider states it for this piece, with its parameters.
            media_type: String,
        },
        /// The last chunk of a stream that ended well, after at least one `Audio`.
        End {
            /// The model the provider names in its answer; `None` when it names none.
            #[serde(default, skip_serializing_if = "Option::is_none")]
            model: Option<String>,
            /// `None` when the provider reports no count.
            #[serde(
                default,
                deserialize_with = "optional_usage",
                skip_serializing_if = "Option::is_none"
            )]
            usage: Option<SpeechUsage>,
        },
    }
});

impl std::fmt::Debug for SpeechChunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Audio { data, media_type } => f
                .debug_struct("Audio")
                .field("data", &format_args!("<{} bytes>", data.len()))
                .field("media_type", media_type)
                .finish(),
            Self::End { model, usage } => f
                .debug_struct("End")
                .field("model", model)
                .field("usage", usage)
                .finish(),
        }
    }
}

object_form!("LlmResponse", {
    #[derive(Debug, Clone, PartialEq)]
    #[serde(deny_unknown_fields)]
    pub struct LlmResponse {
        pub content: Vec<ContentBlock>,
        pub finish_reason: FinishReason,
        /// `None` when the provider reports no count.
        #[serde(
            default,
            deserialize_with = "optional_usage",
            skip_serializing_if = "Option::is_none"
        )]
        pub usage: Option<TokenUsage>,
        pub model_id: String,
        /// The service tier the provider says served the call, in its own word; `None` when it names none.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub service_tier: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub upstream_route: Option<UpstreamRoute>,
    }
});

/// The `phase` of a text that is a remark on the way to the answer.
const COMMENTARY: &str = "commentary";

impl LlmResponse {
    /// Concatenates all [`ContentBlock::Text`] blocks in wire order (`""` if none).
    pub fn text(&self) -> String {
        let mut out = String::new();
        for block in &self.content {
            match block {
                ContentBlock::Text { text, .. } => out.push_str(text),
                ContentBlock::Image { .. }
                | ContentBlock::Document { .. }
                | ContentBlock::ToolUse { .. }
                | ContentBlock::ToolResult { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::RedactedThinking { .. }
                | ContentBlock::ProviderTool { .. } => {}
            }
        }
        out
    }

    /// Concatenates all [`ContentBlock::Thinking`] text blocks in wire order (`""` if none;
    /// excludes [`ContentBlock::RedactedThinking`]).
    pub fn thinking(&self) -> String {
        let mut out = String::new();
        for block in &self.content {
            match block {
                ContentBlock::Thinking { text, .. } => out.push_str(text),
                ContentBlock::Text { .. }
                | ContentBlock::Image { .. }
                | ContentBlock::Document { .. }
                | ContentBlock::ToolUse { .. }
                | ContentBlock::ToolResult { .. }
                | ContentBlock::RedactedThinking { .. }
                | ContentBlock::ProviderTool { .. } => {}
            }
        }
        out
    }

    /// Returns all [`ContentBlock::ToolUse`] blocks in wire order.
    pub fn tool_uses(&self) -> Vec<ToolUseRef<'_>> {
        let mut out = Vec::new();
        for block in &self.content {
            match block {
                ContentBlock::ToolUse {
                    id,
                    name,
                    input,
                    toolset,
                    signature,
                    namespace,
                } => out.push(ToolUseRef {
                    id: id.as_str(),
                    name: name.as_str(),
                    input,
                    toolset: toolset.as_deref(),
                    signature: signature.as_deref(),
                    namespace: namespace.as_deref(),
                }),
                ContentBlock::Text { .. }
                | ContentBlock::Image { .. }
                | ContentBlock::Document { .. }
                | ContentBlock::ToolResult { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::RedactedThinking { .. }
                | ContentBlock::ProviderTool { .. } => {}
            }
        }
        out
    }

    /// The id of the container the provider ran code in, from the last block that names one. Send it
    /// as [`CodeExecution::container`] to go on with the same files.
    pub fn container_id(&self) -> Option<&str> {
        self.content.iter().rev().find_map(|block| match block {
            ContentBlock::ProviderTool { provider, data } => match provider {
                ProviderKind::Anthropic => data.get("container")?.get("id")?.as_str(),
                ProviderKind::Openai => data.get("container_id")?.as_str(),
                ProviderKind::Gemini
                | ProviderKind::Openrouter
                | ProviderKind::OpenaiCompatible
                | ProviderKind::SystemOne => None,
            },
            ContentBlock::Text { .. }
            | ContentBlock::Image { .. }
            | ContentBlock::Document { .. }
            | ContentBlock::ToolUse { .. }
            | ContentBlock::ToolResult { .. }
            | ContentBlock::Thinking { .. }
            | ContentBlock::RedactedThinking { .. } => None,
        })
    }

    /// Wraps `self.content` verbatim as an assistant [`Message`], preserving `Thinking`,
    /// `RedactedThinking`, `ProviderTool`, citations, and `ToolUse.signature` for multi-turn replay.
    pub fn to_assistant_message(&self) -> Message {
        Message {
            role: Role::Assistant,
            content: self.content.clone(),
        }
    }

    /// The text of the final answer: without what a model wrote between the calls of a provider's
    /// tools before it (`spec/v0.3.md` §4.3).
    fn final_text(&self) -> String {
        let mut out = String::new();
        let mut after_tool = false;
        for block in &self.content {
            match block {
                ContentBlock::Text { text, phase, .. } => {
                    if phase.as_deref() != Some(COMMENTARY) {
                        if std::mem::take(&mut after_tool) {
                            out.clear();
                        }
                        out.push_str(text);
                    }
                }
                ContentBlock::ProviderTool { .. } => after_tool = true,
                ContentBlock::Image { .. }
                | ContentBlock::Document { .. }
                | ContentBlock::ToolUse { .. }
                | ContentBlock::ToolResult { .. }
                | ContentBlock::Thinking { .. }
                | ContentBlock::RedactedThinking { .. } => {}
            }
        }
        out
    }

    /// Parses the text of the final answer strictly as JSON (no markdown-fence stripping), failing closed
    /// with [`LlmProviderError::Parse`] on empty or malformed JSON, and on an answer that ended as
    /// [`FinishReason::MalformedOutput`], whatever its text is.
    pub fn parse_json(&self) -> Result<Value, LlmProviderError> {
        if self.finish_reason == FinishReason::MalformedOutput {
            return Err(LlmProviderError::parse(
                "the provider says that the output is malformed",
            ));
        }
        let text = self.final_text();
        serde_json::from_str::<Value>(&text)
            .map_err(|e| LlmProviderError::parse(format!("response text is not valid JSON: {e}")))
    }
}

/// What a provider's [`Chat`](crate::provider::Chat) can send, the same for every model (`spec/v0.3.md` §2.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatCapability {
    Streaming,
    ToolUse,
    StructuredOutputs,
    PromptCaching,
    WebSearch,
    WebFetch,
    CodeExecution,
    FileSearch,
    Mcp,
    ToolSearch,
    ComputerUse,
    /// More than one `system` message before the first `user` or `assistant` message.
    MultipleOpeningSystemMessages,
    /// A `system` message after the first `user` or `assistant` message.
    LaterSystemMessage,
}

closed_names!(ChatCapability, "capability", {
    Streaming => "streaming",
    ToolUse => "tool_use",
    StructuredOutputs => "structured_outputs",
    PromptCaching => "prompt_caching",
    WebSearch => "web_search",
    WebFetch => "web_fetch",
    CodeExecution => "code_execution",
    FileSearch => "file_search",
    Mcp => "mcp",
    ToolSearch => "tool_search",
    ComputerUse => "computer_use",
    MultipleOpeningSystemMessages => "multiple_opening_system_messages",
    LaterSystemMessage => "later_system_message",
});

object_form!("ModelSpec", {
    #[derive(Debug, Clone, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct ModelSpec {
        pub provider: String,
        pub id: String,
        #[serde(default, deserialize_with = "null_as_default")]
        pub aliases: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub display_name: Option<String>,
        #[serde(deserialize_with = "integer")]
        pub context_window: u64,
        #[serde(deserialize_with = "integer")]
        pub max_output: u64,
        pub capabilities: BTreeSet<ChatCapability>,
        #[serde(default, deserialize_with = "null_as_default")]
        pub supported_reasoning: Vec<ReasoningEffort>,
    }
});

object_form!("ModelInfo", {
    /// One model as its provider publishes it in the model list (`spec/v0.3.md` §2.5).
    ///
    /// `None` means the provider does not publish the fact, never that the model lacks it.
    #[derive(Debug, Clone, Default, PartialEq, Eq)]
    #[serde(deny_unknown_fields)]
    pub struct ModelInfo {
        pub id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub display_name: Option<String>,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_integer"
        )]
        pub context_window: Option<u64>,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "optional_integer"
        )]
        pub max_output: Option<u64>,
        /// Kinds of data the model takes: `text`, `image`, `audio`, `video`, `document`, or the
        /// provider's own name for anything else.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub input_modalities: Option<Vec<String>>,
        /// Kinds of data the model gives, named as in `input_modalities`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub output_modalities: Option<Vec<String>>,
        /// Published levels that `LlmRequest.reasoning` can set on this model.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub reasoning_efforts: Option<Vec<ReasoningEffort>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub tool_use: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub structured_outputs: Option<bool>,
        /// Whether the model takes [`ProviderTool::WebSearch`].
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub web_search: Option<bool>,
        /// Whether the model takes [`ProviderTool::CodeExecution`].
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub code_execution: Option<bool>,
    }
});

object_form!("StreamingChunk", {
    #[derive(Debug, Clone, PartialEq)]
    #[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
    pub enum StreamingChunk {
        TextDelta {
            text: String,
            /// The `phase` of the text block.
            #[serde(default, skip_serializing_if = "Option::is_none")]
            phase: Option<String>,
        },
        /// The opaque signature of the current text block, which closes it (Gemini).
        TextSignature {
            signature: String,
        },
        /// Closes the current text block; sent only when another one follows directly.
        #[serde(deserialize_with = "no_fields")]
        TextStop,
        /// A source of the current text block, or of the last one when none is open.
        Citation {
            citation: Citation,
        },
        ThinkingDelta {
            text: String,
        },
        ThinkingSignature {
            provider: ProviderKind,
            signature: String,
        },
        ThinkingEncrypted {
            provider: ProviderKind,
            encrypted: String,
        },
        /// Closes the current reasoning block; sent only when another one follows directly.
        #[serde(deserialize_with = "no_fields")]
        ThinkingStop,
        RedactedThinking {
            data: String,
        },
        /// A whole [`ContentBlock::ProviderTool`].
        ProviderTool {
            provider: ProviderKind,
            data: Map<String, Value>,
        },
        ToolUseStart {
            id: String,
            name: String,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            toolset: Option<String>,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            namespace: Option<String>,
        },
        ToolUseDelta {
            partial_args: String,
        },
        ToolUseSignature {
            signature: String,
        },
        #[serde(deserialize_with = "no_fields")]
        ToolUseStop,
        MessageDelta {
            #[serde(default, skip_serializing_if = "Option::is_none")]
            finish_reason: Option<FinishReason>,
            #[serde(
                default,
                deserialize_with = "optional_usage",
                skip_serializing_if = "Option::is_none"
            )]
            usage: Option<TokenUsage>,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            service_tier: Option<String>,
        },
        ModelId {
            model: String,
        },
        UpstreamRoute {
            route: UpstreamRoute,
        },
    }
});
