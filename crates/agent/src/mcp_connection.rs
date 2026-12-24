//! The client half of MCP over one connection: the handshake, listing a
//! server's tools, and calling one.
//!
//! The host owns the bytes: a child process's stdin and stdout, or HTTP
//! posts. It hands this module one JSON-RPC message at a time through
//! [`McpWire`]. This module does not spawn a process or open a socket.

use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::mcp::McpError;
use crate::mcp_server::MCP_PROTOCOL_VERSION;

/// One JSON-RPC message at a time, each way.
pub trait McpWire {
    /// Send one message, a line of JSON.
    fn send(&mut self, message: &str) -> Result<(), McpError>;
    /// The next message from the server, waited for no longer than
    /// `within`: past it the host gives up and answers with an error.
    fn receive(&mut self, within: Duration) -> Result<String, McpError>;
}

/// How long a server has to answer one request, whatever else it sends
/// meanwhile.
pub const ANSWER_WITHIN: Duration = Duration::from_secs(120);

/// The tool name `mcp.call` takes to list a server's tools.
pub const LIST_TOOLS: &str = "tools/list";

/// The most pages of a server's tool list that are read, so a server that
/// always names a next page does not hold the call forever.
const LIST_PAGES: usize = 50;

/// One server, connected through `wire`. The handshake runs on first use.
#[derive(Debug)]
pub struct McpConnection<W> {
    wire: W,
    next_id: u64,
    ready: bool,
    server: String,
    answer_within: Duration,
}

impl<W: McpWire> McpConnection<W> {
    /// A connection to the server named `server` that has not spoken yet.
    #[must_use]
    pub fn new(wire: W, server: &str) -> Self {
        Self {
            wire,
            next_id: 1,
            ready: false,
            server: server.to_owned(),
            answer_within: ANSWER_WITHIN,
        }
    }

    /// Give the server `limit` to answer each request, not
    /// [`ANSWER_WITHIN`].
    #[must_use]
    pub fn answering_within(mut self, limit: Duration) -> Self {
        self.answer_within = limit;
        self
    }

    /// The host's half.
    pub fn wire_mut(&mut self) -> &mut W {
        &mut self.wire
    }

    /// `tool` with `arguments`, a JSON object or empty; [`LIST_TOOLS`]
    /// lists the server's tools instead, every page of them. The answer is
    /// the tool's text. Any other name is the server's own tool, one named
    /// `list` included.
    pub fn call(&mut self, tool: &str, arguments: &str) -> Result<String, McpError> {
        self.ensure_ready()?;
        if tool == LIST_TOOLS {
            // A server may list its tools a page at a time.
            let mut tools: Vec<Value> = Vec::new();
            let mut cursor: Option<String> = None;
            // The pages share one limit, or a slow server that always names
            // a next page would hold the call for fifty of them.
            let asked = Instant::now();
            for _ in 0..LIST_PAGES {
                let params = match &cursor {
                    Some(cursor) => json!({ "cursor": cursor }),
                    None => json!({}),
                };
                let left = self.answer_within.saturating_sub(asked.elapsed());
                let result = self.request_within("tools/list", &params, left)?;
                if let Some(page) = result.get("tools").and_then(Value::as_array) {
                    tools.extend(page.iter().cloned());
                }
                cursor = result
                    .get("nextCursor")
                    .and_then(Value::as_str)
                    .filter(|next| !next.is_empty())
                    .map(str::to_owned);
                if cursor.is_none() {
                    break;
                }
            }
            return Ok(show_tools(&json!({ "tools": tools })));
        }
        let arguments = if arguments.trim().is_empty() {
            json!({})
        } else {
            serde_json::from_str::<Value>(arguments).map_err(|error| {
                McpError::Transport(format!(
                    "the arguments for {tool} on {} are not JSON: {error}",
                    self.server
                ))
            })?
        };
        let result = self.request(
            "tools/call",
            &json!({ "name": tool, "arguments": arguments }),
        )?;
        let text = content_text(&result);
        if result.get("isError").and_then(Value::as_bool) == Some(true) {
            return Err(McpError::Transport(format!(
                "{tool} on {} failed: {text}",
                self.server
            )));
        }
        Ok(text)
    }

    fn ensure_ready(&mut self) -> Result<(), McpError> {
        if self.ready {
            return Ok(());
        }
        self.request(
            "initialize",
            &json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": { "name": "cutlass", "version": env!("CARGO_PKG_VERSION") },
            }),
        )?;
        self.wire.send(
            &json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }).to_string(),
        )?;
        self.ready = true;
        Ok(())
    }

    fn request(&mut self, method: &str, params: &Value) -> Result<Value, McpError> {
        self.request_within(method, params, self.answer_within)
    }

    /// [`Self::request`], with `limit` left of the time the server has.
    fn request_within(
        &mut self,
        method: &str,
        params: &Value,
        limit: Duration,
    ) -> Result<Value, McpError> {
        let id = self.next_id;
        self.next_id += 1;
        self.wire.send(
            &json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }).to_string(),
        )?;
        // One limit for the whole wait. A limit that started again with
        // each message let a server that sends a progress note now and
        // then, and never its answer, hold the caller for good.
        let asked = Instant::now();
        loop {
            let left = limit
                .checked_sub(asked.elapsed())
                .filter(|left| !left.is_zero());
            let Some(left) = left else {
                return Err(McpError::Transport(format!(
                    "{} did not answer {method} within {} seconds",
                    self.server,
                    self.answer_within.as_secs_f32()
                )));
            };
            let line = self.wire.receive(left)?;
            let Ok(message) = serde_json::from_str::<Value>(&line) else {
                // A server may print something that is not a message.
                continue;
            };
            let has_method = message.get("method").is_some();
            match message.get("id") {
                Some(answer) if !has_method && answer.as_u64() == Some(id) => {
                    if let Some(error) = message.get("error") {
                        let text = error
                            .get("message")
                            .and_then(Value::as_str)
                            .map_or_else(|| error.to_string(), str::to_owned);
                        return Err(McpError::Transport(format!(
                            "{} answered {method} with an error: {text}",
                            self.server
                        )));
                    }
                    return Ok(message.get("result").cloned().unwrap_or(Value::Null));
                }
                Some(asked) if has_method => {
                    // The server asks the client something (sampling, roots,
                    // a ping). Only a ping is answered; the rest are refused.
                    let reply = if message.get("method").and_then(Value::as_str) == Some("ping") {
                        json!({ "jsonrpc": "2.0", "id": asked, "result": {} })
                    } else {
                        json!({
                            "jsonrpc": "2.0",
                            "id": asked,
                            "error": { "code": -32601, "message": "Cutlass does not offer that" },
                        })
                    };
                    self.wire.send(&reply.to_string())?;
                }
                // A notification, or an answer to something else.
                _ => {}
            }
        }
    }
}

/// The text items of a tool result, joined; other items are named.
fn content_text(result: &Value) -> String {
    let Some(items) = result.get("content").and_then(Value::as_array) else {
        return result.to_string();
    };
    let mut out = Vec::new();
    for item in items {
        match item.get("type").and_then(Value::as_str) {
            Some("text") => out.push(
                item.get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
            ),
            Some(other) => out.push(format!("[{other} content left out]")),
            None => out.push(item.to_string()),
        }
    }
    if out.is_empty()
        && let Some(structured) = result.get("structuredContent")
    {
        return structured.to_string();
    }
    out.join("\n")
}

/// One line a tool: its name and description, then its input schema.
fn show_tools(result: &Value) -> String {
    let mut out = String::new();
    for tool in result
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let name = tool.get("name").and_then(Value::as_str).unwrap_or_default();
        let about = tool
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        out.push_str(name);
        if !about.is_empty() {
            out.push_str(": ");
            out.push_str(&about);
        }
        if let Some(schema) = tool.get("inputSchema") {
            out.push_str("\n  arguments: ");
            out.push_str(&schema.to_string());
        }
        out.push('\n');
    }
    if out.is_empty() {
        return "the server lists no tools".to_owned();
    }
    out.trim_end().to_owned()
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::time::{Duration, Instant};

    use serde_json::{Value, json};

    use super::{McpConnection, McpWire};
    use crate::mcp::McpError;

    /// A server written as a function of each request it is sent.
    struct Scripted {
        sent: Vec<Value>,
        queue: VecDeque<String>,
    }

    impl McpWire for Scripted {
        fn send(&mut self, message: &str) -> Result<(), McpError> {
            let value: Value = serde_json::from_str(message).unwrap();
            if let (Some(id), Some(method)) = (
                value.get("id").and_then(Value::as_u64),
                value.get("method").and_then(Value::as_str),
            ) {
                // Noise and a server request come before each answer.
                self.queue.push_back("not json".to_owned());
                self.queue.push_back(
                    json!({"jsonrpc":"2.0","method":"notifications/message","params":{}})
                        .to_string(),
                );
                let result = match method {
                    "initialize" => json!({ "protocolVersion": "2025-06-18", "capabilities": {} }),
                    "tools/list" => json!({ "tools": [{
                        "name": "weather",
                        "description": "The weather\n in a city.",
                        "inputSchema": { "type": "object" },
                    }]}),
                    "tools/call" if value["params"]["name"] == "weather" => json!({
                        "content": [{ "type": "text", "text": format!("sunny in {}", value["params"]["arguments"]["city"].as_str().unwrap_or("?")) }],
                    }),
                    "tools/call" => json!({
                        "content": [{ "type": "text", "text": "no such tool" }],
                        "isError": true,
                    }),
                    _ => json!({}),
                };
                if method == "tools/call" {
                    self.queue
                        .push_back(json!({"jsonrpc":"2.0","id":"s1","method":"ping"}).to_string());
                }
                self.queue
                    .push_back(json!({ "jsonrpc": "2.0", "id": id, "result": result }).to_string());
            }
            self.sent.push(value);
            Ok(())
        }

        fn receive(&mut self, _within: Duration) -> Result<String, McpError> {
            self.queue
                .pop_front()
                .ok_or_else(|| McpError::Transport("closed".to_owned()))
        }
    }

    /// A server whose tool list comes in two pages, and that has a tool of
    /// its own named `list`.
    #[derive(Default)]
    struct Paged {
        cursors: Vec<Value>,
        queue: VecDeque<String>,
    }

    impl McpWire for Paged {
        fn send(&mut self, message: &str) -> Result<(), McpError> {
            let value: Value = serde_json::from_str(message).unwrap();
            let (Some(id), Some(method)) = (
                value.get("id").and_then(Value::as_u64),
                value.get("method").and_then(Value::as_str),
            ) else {
                return Ok(());
            };
            let tool = |name: &str| json!({ "name": name, "inputSchema": { "type": "object" } });
            let result = match method {
                "tools/list" => {
                    let cursor = value["params"]["cursor"].clone();
                    self.cursors.push(cursor.clone());
                    if cursor.is_null() {
                        json!({ "tools": [tool("one"), tool("two")], "nextCursor": "more" })
                    } else {
                        json!({ "tools": [tool("three"), tool("list")] })
                    }
                }
                "tools/call" => json!({
                    "content": [{ "type": "text", "text": format!("ran {}", value["params"]["name"]) }],
                }),
                _ => json!({}),
            };
            self.queue
                .push_back(json!({ "jsonrpc": "2.0", "id": id, "result": result }).to_string());
            Ok(())
        }

        fn receive(&mut self, _within: Duration) -> Result<String, McpError> {
            self.queue
                .pop_front()
                .ok_or_else(|| McpError::Transport("closed".to_owned()))
        }
    }

    #[test]
    fn every_page_of_a_tool_list_is_read_and_a_tool_named_list_is_called() {
        let mut connection = McpConnection::new(Paged::default(), "paged");
        let listed = connection.call("tools/list", "").unwrap();
        let names: Vec<&str> = listed
            .lines()
            .filter(|line| !line.starts_with(' '))
            .collect();
        assert_eq!(names, ["one", "two", "three", "list"]);
        assert_eq!(connection.wire_mut().cursors, [Value::Null, json!("more")]);
        // `list` is the server's tool, not another word for the listing.
        assert_eq!(connection.call("list", "").unwrap(), "ran \"list\"");
    }

    /// A server that takes its time over each page and always has another.
    #[derive(Default)]
    struct Endless {
        pages: usize,
        queue: VecDeque<String>,
    }

    impl McpWire for Endless {
        fn send(&mut self, message: &str) -> Result<(), McpError> {
            let value: Value = serde_json::from_str(message).unwrap();
            let Some(id) = value.get("id").and_then(Value::as_u64) else {
                return Ok(());
            };
            let result = if value["method"] == "tools/list" {
                self.pages += 1;
                json!({ "tools": [], "nextCursor": "more" })
            } else {
                json!({})
            };
            self.queue
                .push_back(json!({ "jsonrpc": "2.0", "id": id, "result": result }).to_string());
            Ok(())
        }

        fn receive(&mut self, _within: Duration) -> Result<String, McpError> {
            std::thread::sleep(Duration::from_millis(50));
            self.queue
                .pop_front()
                .ok_or_else(|| McpError::Transport("closed".to_owned()))
        }
    }

    #[test]
    fn the_pages_of_a_tool_list_share_one_limit() {
        let mut connection = McpConnection::new(Endless::default(), "endless")
            .answering_within(Duration::from_millis(200));
        let error = connection.call("tools/list", "").unwrap_err();
        assert!(error.to_string().contains("did not answer"), "{error}");
        let pages = connection.wire_mut().pages;
        assert!((1..=5).contains(&pages), "{pages}");
    }

    #[test]
    fn a_connection_shakes_hands_lists_and_calls() {
        let mut connection = McpConnection::new(
            Scripted {
                sent: Vec::new(),
                queue: VecDeque::new(),
            },
            "local",
        );
        let tools = connection.call("tools/list", "").unwrap();
        assert!(
            tools.starts_with("weather: The weather in a city."),
            "{tools}"
        );
        assert!(
            tools.contains("arguments: {\"type\":\"object\"}"),
            "{tools}"
        );
        let answer = connection.call("weather", r#"{"city":"Accra"}"#).unwrap();
        assert_eq!(answer, "sunny in Accra");
        let failed = connection.call("other", "{}").unwrap_err();
        assert!(failed.to_string().contains("no such tool"), "{failed}");
        assert!(connection.call("weather", "not json").is_err());
        let sent = &connection.wire_mut().sent;
        let methods: Vec<&str> = sent
            .iter()
            .filter_map(|message| message.get("method").and_then(Value::as_str))
            .collect();
        assert_eq!(
            methods,
            [
                "initialize",
                "notifications/initialized",
                "tools/list",
                "tools/call",
                "tools/call",
            ],
            "the handshake runs once"
        );
        // The server's ping was answered.
        assert!(
            sent.iter()
                .any(|message| message["id"] == "s1" && message.get("result").is_some())
        );
    }

    /// A server that sends a note whenever it is waited on and never the
    /// answer.
    struct Chatty {
        waits: Vec<Duration>,
    }

    impl McpWire for Chatty {
        fn send(&mut self, _message: &str) -> Result<(), McpError> {
            Ok(())
        }

        fn receive(&mut self, within: Duration) -> Result<String, McpError> {
            self.waits.push(within);
            std::thread::sleep(within.min(Duration::from_millis(5)));
            Ok(json!({"jsonrpc":"2.0","method":"notifications/progress","params":{}}).to_string())
        }
    }

    #[test]
    fn a_server_that_only_sends_notes_is_given_up_on() {
        let limit = Duration::from_millis(60);
        let mut connection =
            McpConnection::new(Chatty { waits: Vec::new() }, "chatty").answering_within(limit);
        let asked = Instant::now();
        let error = connection.call("weather", "{}").unwrap_err();
        let took = asked.elapsed();
        assert!(
            error
                .to_string()
                .contains("chatty did not answer initialize"),
            "{error}"
        );
        // It is the whole wait that is limited, with room for a slow
        // machine, and each wait handed to the host is what is left of it.
        assert!(took >= limit, "{took:?}");
        assert!(took < Duration::from_secs(5), "{took:?}");
        let waits = &connection.wire_mut().waits;
        assert!(waits.len() > 1, "{waits:?}");
        assert!(waits.iter().all(|wait| *wait <= limit), "{waits:?}");
        assert!(waits.first() > waits.last(), "{waits:?}");
    }
}
