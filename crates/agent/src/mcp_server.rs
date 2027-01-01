//! The registry served over MCP: JSON-RPC 2.0, one message a line.
//!
//! The host reads a line, hands it to [`McpServer::handle`], and writes the
//! answer, if any, as one line. The model loop stays in the client. A tool
//! name is the registry name with `_` for `.`, since clients refuse dots.
//! `draft_apply` takes its JSON object as the arguments; every other tool
//! takes its text in `input`.

use serde_json::{Map, Value, json};

use crate::r#loop::ToolSink;
use crate::model::ToolCall;
use crate::tools::{TOOL_NAMES, tool_definitions};

/// The protocol version this server answers with when the client names
/// none, or one it does not speak.
pub const MCP_PROTOCOL_VERSION: &str = "2025-06-18";

/// The protocol versions this server speaks; what it does is the same in
/// each.
const SPOKEN_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];

/// The tools a host that serves Cutlass's own projects adds: the projects
/// listed, one made, and one opened for the other tools to work on.
pub const PROJECT_TOOLS: &[&str] = &[
    "project.list",
    "project.new",
    "project.open",
    "project.delete",
];

/// What each of [`PROJECT_TOOLS`] does, for the client.
fn project_description(tool: &str) -> &'static str {
    match tool {
        "project.list" => {
            "The projects Cutlass keeps, newest first: each one's id, name, length, when it was \
             last saved, and whether it is the one open here or open in the Cutlass window. \
             input: nothing, or words a project's name holds to list only those."
        }
        "project.new" => {
            "Make a new empty project where Cutlass keeps its projects, as the window's New \
             project does, and open it here. input: its name, or nothing for the next \
             \"Project N\". Answers its id."
        }
        "project.delete" => {
            "Delete a project project_new made on this connection, for good, with everything \
             in its folder; it cannot be undone. For a build that failed part-way or a probe. \
             Any other project is the user's and is refused. The project open here and one \
             another Cutlass holds (the window, or another cutlass mcp) are refused, and the \
             refusal names the holding process and its lock file. A name no project has \
             answers \"nothing deleted\", not an error. input: its id or its exact name, from \
             project_list."
        }
        _ => {
            "Open a project here, for the draft, player and export tools to work on; the one \
             open before is saved and let go. input: its id or its exact name, from \
             project_list. A project the Cutlass window has open is worked on through the window."
        }
    }
}

/// Answers MCP requests by running tools on `sink`.
#[derive(Debug)]
pub struct McpServer<S> {
    sink: S,
    name: String,
    version: String,
    /// The sink runs [`PROJECT_TOOLS`] too.
    projects: bool,
    /// Object tools supplied by this host, separate from the model registry.
    extra: Vec<(&'static str, Value)>,
}

impl<S: ToolSink> McpServer<S> {
    /// Serves `sink`, naming itself `name` at `version` to the client.
    #[must_use]
    pub fn new(sink: S, name: &str, version: &str) -> Self {
        Self {
            sink,
            name: name.to_owned(),
            version: version.to_owned(),
            projects: false,
            extra: Vec::new(),
        }
    }

    /// Offer a host tool whose arguments go to the sink as one JSON object.
    pub fn add_tool(&mut self, name: &'static str, description: &str, schema: Value) {
        self.extra.push((
            name,
            json!({
                "name": name.replace('.', "_"), "description": description, "inputSchema": schema,
            }),
        ));
    }

    /// Serve [`PROJECT_TOOLS`] as well, which `sink` runs: a host on
    /// Cutlass's own projects, which opens one when asked.
    #[must_use]
    pub fn with_projects(mut self) -> Self {
        self.projects = true;
        self
    }

    /// The tools the server runs.
    pub fn sink(&self) -> &S {
        &self.sink
    }

    /// The tools the server runs, to change between messages.
    pub fn sink_mut(&mut self) -> &mut S {
        &mut self.sink
    }

    /// One message in, its answer out. A notification has no answer. A
    /// batch, which the older protocol versions allow, is answered as one:
    /// the answers of its requests in a list.
    pub fn handle(&mut self, line: &str) -> Option<String> {
        let message: Value = match serde_json::from_str(line) {
            Ok(message) => message,
            Err(error) => {
                return Some(failure(
                    &Value::Null,
                    -32700,
                    &format!("parse error: {error}"),
                ));
            }
        };
        match message {
            Value::Array(batch) if batch.is_empty() => {
                Some(failure(&Value::Null, -32600, "an empty batch"))
            }
            Value::Array(batch) => {
                let answers: Vec<Value> = batch
                    .iter()
                    .filter_map(|message| self.handle_one(message))
                    .collect();
                (!answers.is_empty()).then(|| Value::Array(answers).to_string())
            }
            message => self.handle_one(&message).map(|answer| answer.to_string()),
        }
    }

    fn handle_one(&mut self, message: &Value) -> Option<Value> {
        let id = message.get("id").cloned();
        let Some(method) = message.get("method").and_then(Value::as_str) else {
            // A response from the client, or nothing we know.
            return id.map(|id| failure_value(&id, -32600, "invalid request"));
        };
        // A message with no id is a notification: nothing runs for one and
        // nothing is answered, so a tool is never run unseen.
        let id = id?;
        let params = message.get("params").cloned().unwrap_or(Value::Null);
        let result = match method {
            "initialize" => Ok(self.initialize(&params)),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({ "tools": self.tool_list() })),
            "tools/call" => self.call(&params),
            other if other.starts_with("notifications/") => return None,
            other => Err((-32601, format!("method not found: {other}"))),
        };
        Some(match result {
            Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
            Err((code, message)) => failure_value(&id, code, &message),
        })
    }

    fn initialize(&self, params: &Value) -> Value {
        // The client's version when this server speaks it, else its own,
        // for the client to take or leave.
        let version = params
            .get("protocolVersion")
            .and_then(Value::as_str)
            .filter(|asked| SPOKEN_VERSIONS.contains(asked))
            .unwrap_or(MCP_PROTOCOL_VERSION);
        let mut instructions = String::new();
        if self.projects {
            instructions.push_str(
                "Open a project first: project_list names Cutlass's projects, project_new makes \
                 one and project_open opens one; project_delete deletes one you made on this \
                 connection, for good (a failed build or a probe). ",
            );
        }
        instructions.push_str(
            "Read with draft_query first: every write sends the revision it read. Times are \
             microseconds. draft_apply runs its requests as one undo step.",
        );
        json!({
            "protocolVersion": version,
            "capabilities": { "tools": { "listChanged": false } },
            "serverInfo": { "name": self.name, "version": self.version },
            "instructions": instructions,
        })
    }

    /// Each tool with its input schema, the project tools last when served.
    fn tool_list(&self) -> Vec<Value> {
        let mut tools = tool_list();
        tools.extend(self.extra.iter().map(|(_, definition)| definition.clone()));
        if self.projects {
            tools.extend(PROJECT_TOOLS.iter().map(|tool| {
                json!({
                    "name": tool.replace('.', "_"),
                    "description": project_description(tool),
                    "inputSchema": input_schema(tool),
                })
            }));
        }
        tools
    }

    fn call(&mut self, params: &Value) -> Result<Value, (i64, String)> {
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| (-32602, "tools/call needs a name".to_owned()))?;
        // The helper is the in-app loop's own; a client has no such tool.
        let served = |tool: &&str| {
            TOOL_NAMES.contains(tool) || (self.projects && PROJECT_TOOLS.contains(tool))
        };
        let extra = self.extra.iter().find(|(_, spec)| spec["name"] == name);
        let Some(tool) = registry_name(name)
            .filter(served)
            .or_else(|| extra.map(|e| e.0))
        else {
            return Err((
                -32602,
                format!("unknown tool {name}; tools/list names the tools"),
            ));
        };
        let arguments = params.get("arguments").cloned().unwrap_or(Value::Null);
        let arguments = if extra.is_some() || takes_object(tool) {
            arguments.to_string()
        } else {
            match input_text(name, &arguments) {
                Ok(text) => text,
                Err(refusal) => {
                    return Ok(json!({
                        "content": [{ "type": "text", "text": refusal }],
                        "isError": true,
                    }));
                }
            }
        };
        let outcome = self.sink.run_tool(&ToolCall {
            id: String::new(),
            name: tool.to_owned(),
            arguments,
        });
        let mut content = vec![json!({ "type": "text", "text": outcome.content })];
        if let Some(picture) = outcome.picture {
            content.push(json!({
                "type": "image",
                "data": picture.data,
                "mimeType": picture.media_type,
            }));
        }
        Ok(json!({ "content": content, "isError": outcome.is_error }))
    }
}

/// The text a tool that takes one `input` was sent. Nothing at all is no
/// text, and a number is its digits, as a time is often sent; any other
/// key, or an input that is not text or a number, is refused rather than
/// run as if nothing were asked.
fn input_text(name: &str, arguments: &Value) -> Result<String, String> {
    let fields = match arguments {
        Value::Null => return Ok(String::new()),
        Value::Object(fields) => fields,
        other => {
            return Err(format!(
                "{name} takes its arguments as an object, {{\"input\": \"...\"}}, not {other}"
            ));
        }
    };
    if let Some(key) = fields.keys().find(|key| *key != "input") {
        return Err(format!(
            "{name} has no argument {key}; it takes one text, {{\"input\": \"...\"}}"
        ));
    }
    match fields.get("input") {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Number(number)) => Ok(number.to_string()),
        Some(other) => Err(format!("{name} takes its input as text, not {other}")),
    }
}

fn failure(id: &Value, code: i64, message: &str) -> String {
    failure_value(id, code, message).to_string()
}

fn failure_value(id: &Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message },
    })
}

/// The registry name for an MCP tool name.
pub(crate) fn registry_name(name: &str) -> Option<&'static str> {
    TOOL_NAMES
        .iter()
        .copied()
        .chain([crate::delegate::DELEGATE])
        .chain(PROJECT_TOOLS.iter().copied())
        .find(|tool| tool.replace('.', "_") == name)
}

/// Each tool with its input schema.
fn tool_list() -> Vec<Value> {
    tool_definitions()
        .into_iter()
        .map(|definition| {
            json!({
                "name": definition.name.replace('.', "_"),
                "description": definition.description,
                "inputSchema": input_schema(&definition.name),
            })
        })
        .collect()
}

/// Tools whose arguments are a JSON object rather than one `input` text.
pub(crate) fn takes_object(tool: &str) -> bool {
    matches!(
        tool,
        "draft.apply"
            | "sandbox.run"
            | "track.start"
            | "sync.start"
            | "select.object"
            | "settings.set"
            | "mcp.call"
    )
}

pub(crate) fn input_schema(tool: &str) -> Value {
    if tool == "sandbox.run" {
        return json!({
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "description": "A Rhai script. `input` holds the input; the last \
                        expression is the answer, such as #{ gaps: [] }.",
                },
                "input": { "description": "Any JSON value the script reads as `input`." },
            },
            "required": ["source"],
        });
    }
    if tool == "track.start" {
        return json!({
            "type": "object",
            "properties": {
                "target": { "type": "string", "description": "The video clip's id." },
                "at_us": {
                    "type": "integer",
                    "description": "The timeline time the box is on, in microseconds.",
                },
                "box": {
                    "type": "array",
                    "items": { "type": "number" },
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "x0, y0, x1, y1: two opposite corners in canvas units, \
                        as clip positions are (0 the middle, 1 half the canvas, y up).",
                },
                "mode": { "type": "string", "enum": ["object", "plane"] },
                "followers": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "The video, sticker or text clips that move with it.",
                },
                "masks": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "The video or sticker clips whose mask moves with it \
                        instead; a clip with no mask gets a box. The target may be one.",
                },
            },
            "required": ["target", "at_us", "box"],
        });
    }
    if tool == "sync.start" {
        return json!({
            "type": "object",
            "properties": {
                "clips": {
                    "type": "array",
                    "items": { "type": "string" },
                    "minItems": 2,
                    "maxItems": crate::sync_tool::MOST_SYNC_CLIPS,
                    "description": "The ids of the clips that recorded the same moment.",
                },
            },
            "required": ["clips"],
        });
    }
    if tool == "select.object" {
        let unit = "in the clip's own picture as it shows, after its crop or fill: -1 to 1 across it, y up";
        return json!({
            "type": "object",
            "properties": {
                "segment_id": { "type": "string", "description": "The video or photo clip's id." },
                "at_us": {
                    "type": "integer",
                    "description": "The timeline time of the frame to select on; the clip's first frame when left out.",
                },
                "taps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "x": { "type": "number" },
                            "y": { "type": "number" },
                            "keep": { "type": "boolean", "description": "false takes out what is under it; true when left out." },
                        },
                        "required": ["x", "y"],
                    },
                    "description": format!("Taps on the object, {unit}."),
                },
                "box": {
                    "type": "array",
                    "items": { "type": "number" },
                    "minItems": 4,
                    "maxItems": 4,
                    "description": format!("x0, y0, x1, y1: two opposite corners of a box around the object, {unit}."),
                },
                "shrink": { "type": "integer", "description": "Pixels of the media the edge is pulled in by (0 to 256)." },
                "feather": { "type": "integer", "description": "Pixels of the media the edge fades over (0 to 256)." },
                "invert": { "type": "boolean", "description": "Keep everything but the object." },
                "snap": { "type": "boolean", "description": "Move the model's coarse edge onto the object's own edge by colour; on unless false." },
                "follow": { "type": "boolean", "description": "Follow the tapped object through a video with Remove BG's custom removal instead of holding one frame's outline." },
            },
            "required": ["segment_id"],
        });
    }
    if tool == "mcp.call" {
        return json!({
            "type": "object",
            "properties": {
                "server": { "type": "string", "description": "The server's name in settings." },
                "tool": {
                    "type": "string",
                    "description": "The tool to call, or tools/list for the server's tools.",
                },
                "arguments": { "type": "object", "description": "The tool's arguments." },
            },
            "required": ["server", "tool"],
        });
    }
    if tool == "settings.set" {
        return json!({
            "type": "object",
            "properties": {
                "expected_generation": {
                    "type": "integer",
                    "description": "The generation settings_get returned.",
                },
                "changes": {
                    "type": "object",
                    "description": "Merged into the settings settings_get shows; null removes a key. \
                        mcp_servers, skill_folders and shortcuts take only the entries to add or change.",
                },
            },
            "required": ["expected_generation", "changes"],
        });
    }
    if tool == "player.look" {
        // The one tool whose text may be left out.
        return json!({
            "type": "object",
            "properties": {
                "input": { "type": "string", "description": input_hint(tool) },
            },
        });
    }
    if tool == "draft.apply" {
        return json!({
            "type": "object",
            "properties": {
                "expected_revision": {
                    "type": "integer",
                    "description": "The revision draft_query returned.",
                },
                "requests": {
                    "type": "array",
                    "description": "Session requests, each with its kind in op, such as \
                        {\"op\":\"move\",\"segment_id\":\"a\",\"track_id\":\"t\",\"start\":0}.",
                    "items": { "type": "object" },
                },
                "dry_run": { "type": "boolean" },
                "request_id": {
                    "type": "string",
                    "description": "Optional. Send the same combo again under the id it \
                        committed with, after a lost answer, and it is answered again, not \
                        written twice; another combo under that id is refused. A dry run or \
                        a refused combo does not use up its id.",
                },
            },
            "required": ["expected_revision", "requests"],
        });
    }
    if let Some((hint, required)) = match tool {
        "project.list" => Some(("Words the names hold, or nothing for every project.", false)),
        "project.new" => Some((
            "The new project's name, one no project has yet, or nothing.",
            false,
        )),
        "project.open" => Some(("The project's id or exact name.", true)),
        "project.delete" => Some((
            "The id or exact name of a project project_new made on this connection.",
            true,
        )),
        _ => None,
    } {
        let schema = json!({
            "type": "object",
            "properties": { "input": { "type": "string", "description": hint } },
        });
        return if required {
            json!({ "type": "object", "properties": schema["properties"], "required": ["input"] })
        } else {
            schema
        };
    }
    let hint = input_hint(tool);
    if hint.is_empty() {
        return json!({ "type": "object", "properties": {} });
    }
    let mut properties = Map::new();
    properties.insert(
        "input".to_owned(),
        json!({ "type": "string", "description": hint }),
    );
    json!({ "type": "object", "properties": properties, "required": ["input"] })
}

/// How a tool reads its text, or empty for a tool that takes none.
pub(crate) fn input_hint(tool: &str) -> &'static str {
    match tool {
        "draft.query" => {
            "project | full | track <id> | segment <id> | text_box <id> [<time_us>] | range <start_us> <end_us> | materials | material <id> | ops | ops <kind> ..."
        }
        "draft.undo" | "draft.redo" | "draft.clear_history" => {
            "<revision>: the revision draft_query returned"
        }
        "player.seek" => "<time_us>",
        "player.look" => {
            "[<time_us>] [size=<short side px>|size=canvas]; nothing is a small look at the playhead"
        }
        "media.probe" => "A file path.",
        "speech.start" => "<start_us> <duration_us> [model=<id>] [language=<code>]",
        "speech.poll" => "The job id speech_start returned.",
        "voice.start" => "[voice=<id>] [speed=<0.5 to 2>] <text>",
        "voice.poll" => "The job id voice_start returned.",
        "beats.mark" => "The audio clip's id.",
        "cuts.find" => "<clip id> [split]",
        "audio.normalize" => "<clip id> [<clip id> ...] [lufs=<target>]",
        "track.poll" => "The job id track_start returned.",
        "sync.poll" => "The job id sync_start returned.",
        "catalog.search" => "Words to search for.",
        "package.ensure" => "A package id.",
        "export.start" => {
            "new <path> [size=<short side>] [lufs=<target>|off] [ceiling=<dBTP>|off] | replace <path> [...] | loudness [lufs=...] [ceiling=...]"
        }
        "export.poll" => "The job id export_start returned.",
        "skill.load" => "A skill name, or what the skill is for, or list.",
        "agent.delegate" => "The task in full, as the helper sees nothing of this chat.",
        _ => "",
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::{McpServer, PROJECT_TOOLS};
    use crate::r#loop::{ToolOutcome, ToolSink};
    use crate::model::ToolCall;
    use crate::tools::TOOL_NAMES;

    #[derive(Default)]
    struct Echo {
        calls: Vec<ToolCall>,
    }

    impl ToolSink for Echo {
        fn run_tool(&mut self, call: &ToolCall) -> ToolOutcome {
            self.calls.push(call.clone());
            ToolOutcome {
                content: format!("ran {}", call.name),
                is_error: call.arguments == "fail",
                picture: (call.name == "player.look").then(|| crate::Picture::jpeg(b"frame")),
            }
        }
    }

    fn ask(server: &mut McpServer<Echo>, message: &Value) -> Value {
        serde_json::from_str(&server.handle(&message.to_string()).unwrap()).unwrap()
    }

    #[test]
    fn the_project_tools_are_served_only_when_asked_for() {
        let call = json!({"jsonrpc":"2.0","id":2,"method":"tools/call",
            "params":{"name":"project_open","arguments":{"input":"Intro"}}});
        let list = json!({"jsonrpc":"2.0","id":1,"method":"tools/list"});
        let mut plain = McpServer::new(Echo { calls: Vec::new() }, "cutlass", "1");
        let tools = ask(&mut plain, &list);
        assert_eq!(
            tools["result"]["tools"].as_array().unwrap().len(),
            TOOL_NAMES.len()
        );
        assert!(
            ask(&mut plain, &call)["error"]["message"]
                .as_str()
                .unwrap()
                .contains("unknown tool")
        );

        let mut projects =
            McpServer::new(Echo { calls: Vec::new() }, "cutlass", "1").with_projects();
        let tools = ask(&mut projects, &list);
        let tools = tools["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), TOOL_NAMES.len() + PROJECT_TOOLS.len());
        let open = tools
            .iter()
            .find(|tool| tool["name"] == "project_open")
            .unwrap();
        assert_eq!(open["inputSchema"]["required"], json!(["input"]));
        let new = tools
            .iter()
            .find(|tool| tool["name"] == "project_new")
            .unwrap();
        assert!(new["inputSchema"].get("required").is_none());
        assert_eq!(text_of(&ask(&mut projects, &call)), "ran project.open");
        assert_eq!(projects.sink().calls[0].arguments, "Intro");
        let started = ask(
            &mut projects,
            &json!({"jsonrpc":"2.0","id":3,"method":"initialize","params":{}}),
        );
        assert!(
            started["result"]["instructions"]
                .as_str()
                .unwrap()
                .starts_with("Open a project first")
        );
    }

    fn text_of(answer: &Value) -> &str {
        answer["result"]["content"][0]["text"].as_str().unwrap()
    }

    #[test]
    fn initialize_lists_tools_and_answers_ping() {
        let mut server = McpServer::new(Echo::default(), "cutlass", "0.1.0");
        let reply = ask(
            &mut server,
            &json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}),
        );
        assert_eq!(reply["result"]["protocolVersion"], "2025-03-26");
        assert_eq!(reply["result"]["serverInfo"]["name"], "cutlass");
        assert!(
            server
                .handle(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
                .is_none()
        );
        let tools = ask(
            &mut server,
            &json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}),
        );
        let tools = tools["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), TOOL_NAMES.len());
        for tool in tools {
            let name = tool["name"].as_str().unwrap();
            assert!(
                name.chars()
                    .all(|letter| letter.is_ascii_alphanumeric() || letter == '_'),
                "{name}"
            );
            assert_eq!(tool["inputSchema"]["type"], "object");
        }
        let ping = ask(
            &mut server,
            &json!({"jsonrpc":"2.0","id":"p","method":"ping"}),
        );
        assert_eq!(ping["id"], "p");
        assert_eq!(ping["result"], json!({}));
    }

    #[test]
    fn a_look_takes_its_time_or_nothing_and_answers_with_an_image() {
        let mut server = McpServer::new(Echo::default(), "cutlass", "0.1.0");
        let tools = ask(
            &mut server,
            &json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}),
        );
        let look = tools["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|tool| tool["name"] == "player_look")
            .unwrap();
        // Its text may be left out, unlike every other tool with one.
        assert_eq!(look["inputSchema"]["properties"]["input"]["type"], "string");
        assert!(look["inputSchema"].get("required").is_none());
        let reply = ask(
            &mut server,
            &json!({"jsonrpc":"2.0","id":2,"method":"tools/call",
                "params":{"name":"player_look","arguments":{}}}),
        );
        assert_eq!(
            reply["result"]["content"],
            json!([
                { "type": "text", "text": "ran player.look" },
                { "type": "image", "data": "ZnJhbWU=", "mimeType": "image/jpeg" },
            ])
        );
        assert_eq!(server.sink().calls[0].arguments, "");
        ask(
            &mut server,
            &json!({"jsonrpc":"2.0","id":3,"method":"tools/call",
                "params":{"name":"player_look","arguments":{"input":"500000"}}}),
        );
        assert_eq!(server.sink().calls[1].arguments, "500000");
        // A tool with no picture answers with its text alone.
        let plain = ask(
            &mut server,
            &json!({"jsonrpc":"2.0","id":4,"method":"tools/call",
                "params":{"name":"draft_query","arguments":{"input":"project"}}}),
        );
        assert_eq!(plain["result"]["content"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn a_call_runs_the_registry_tool_with_its_text() {
        let mut server = McpServer::new(Echo::default(), "cutlass", "0.1.0");
        let reply = ask(
            &mut server,
            &json!({"jsonrpc":"2.0","id":3,"method":"tools/call",
                "params":{"name":"draft_query","arguments":{"input":"project"}}}),
        );
        assert_eq!(reply["result"]["content"][0]["text"], "ran draft.query");
        assert_eq!(reply["result"]["isError"], false);
        let apply = json!({"expected_revision":0,"requests":[]});
        ask(
            &mut server,
            &json!({"jsonrpc":"2.0","id":4,"method":"tools/call",
                "params":{"name":"draft_apply","arguments":apply}}),
        );
        let failed = ask(
            &mut server,
            &json!({"jsonrpc":"2.0","id":5,"method":"tools/call",
                "params":{"name":"player_seek","arguments":{"input":"fail"}}}),
        );
        assert_eq!(failed["result"]["isError"], true);
        let calls = &server.sink().calls;
        assert_eq!(calls[0].name, "draft.query");
        assert_eq!(calls[0].arguments, "project");
        assert_eq!(calls[1].name, "draft.apply");
        assert_eq!(
            serde_json::from_str::<Value>(&calls[1].arguments).unwrap(),
            apply
        );
    }

    #[test]
    fn an_input_that_is_not_text_is_refused_or_read_as_its_digits() {
        let mut server = McpServer::new(Echo::default(), "cutlass", "0.1.0");
        let call = |server: &mut McpServer<Echo>, name: &str, arguments: Value| {
            ask(
                server,
                &json!({"jsonrpc":"2.0","id":1,"method":"tools/call",
                    "params":{"name":name,"arguments":arguments}}),
            )["result"]
                .clone()
        };
        // A number is its digits, so a time may be sent as one.
        call(&mut server, "player_look", json!({"input": 2_000_000}));
        assert_eq!(server.sink().calls[0].arguments, "2000000");
        // Nothing, or a null input, is no text.
        call(&mut server, "player_look", json!({"input": null}));
        call(&mut server, "draft_undo", Value::Null);
        assert_eq!(server.sink().calls[1].arguments, "");
        assert_eq!(server.sink().calls[2].arguments, "");
        for (name, arguments, says) in [
            (
                "catalog_search",
                json!({"query": "blur"}),
                "no argument query",
            ),
            ("player_look", json!({"input": true}), "as text"),
            ("draft_query", json!({"input": ["project"]}), "as text"),
            ("draft_query", json!("project"), "as an object"),
        ] {
            let refused = call(&mut server, name, arguments);
            assert_eq!(refused["isError"], true, "{name}");
            let text = refused["content"][0]["text"].as_str().unwrap();
            assert!(text.contains(says), "{text}");
        }
        assert_eq!(server.sink().calls.len(), 3, "a refused call does not run");
    }

    #[test]
    fn unknown_methods_tools_and_bad_lines_are_errors() {
        let mut server = McpServer::new(Echo::default(), "cutlass", "0.1.0");
        let unknown = ask(
            &mut server,
            &json!({"jsonrpc":"2.0","id":6,"method":"resources/list"}),
        );
        assert_eq!(unknown["error"]["code"], -32601);
        let tool = ask(
            &mut server,
            &json!({"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"draft.query"}}),
        );
        assert_eq!(tool["error"]["code"], -32602);
        let parse: Value = serde_json::from_str(&server.handle("{").unwrap()).unwrap();
        assert_eq!(parse["error"]["code"], -32700);
        // The in-app helper is not a tool a client has.
        let helper = ask(
            &mut server,
            &json!({"jsonrpc":"2.0","id":8,"method":"tools/call",
                "params":{"name":"agent_delegate","arguments":{"input":"look"}}}),
        );
        assert_eq!(helper["error"]["code"], -32602);
        assert!(server.sink().calls.is_empty());
    }

    #[test]
    fn a_version_it_does_not_speak_a_batch_and_a_call_with_no_id() {
        let mut server = McpServer::new(Echo::default(), "cutlass", "0.1.0");
        let old = ask(
            &mut server,
            &json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"1999-01-01"}}),
        );
        assert_eq!(
            old["result"]["protocolVersion"],
            super::MCP_PROTOCOL_VERSION
        );
        // A batch is answered as one list, without its notifications.
        let batch = json!([
            {"jsonrpc":"2.0","id":2,"method":"ping"},
            {"jsonrpc":"2.0","method":"notifications/initialized"},
            {"jsonrpc":"2.0","id":3,"method":"tools/call",
                "params":{"name":"draft_query","arguments":{"input":"project"}}},
        ]);
        let answers: Value =
            serde_json::from_str(&server.handle(&batch.to_string()).unwrap()).unwrap();
        let answers = answers.as_array().unwrap();
        assert_eq!(answers.len(), 2);
        assert_eq!(answers[0]["id"], 2);
        assert_eq!(
            answers[1]["result"]["content"][0]["text"],
            "ran draft.query"
        );
        let empty: Value = serde_json::from_str(&server.handle("[]").unwrap()).unwrap();
        assert_eq!(empty["error"]["code"], -32600);
        // A tool call sent with no id is a notification: it does not run.
        let ran = server.sink().calls.len();
        let unseen = json!({"jsonrpc":"2.0","method":"tools/call",
            "params":{"name":"draft_apply","arguments":{"expected_revision":0,"requests":[]}}});
        assert!(server.handle(&unseen.to_string()).is_none());
        assert_eq!(server.sink().calls.len(), ran);
    }
}
