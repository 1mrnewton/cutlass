//! The harness for the open project.
//!
//! One ask becomes model rounds. Tool results go back to the model. Draft
//! writes are one session combo. Settings writes use the settings generation.
//! The desktop injects the player, media, speech, catalog, packages, export,
//! sandbox executor, and MCP transport. This crate does not open media, start
//! a download, or open a socket.

#![forbid(unsafe_code)]

mod angle_view;
mod anthropic;
mod approval;
mod chat;
mod chat_file;
mod delegate;
mod draft;
mod forward;
mod heard;
mod r#loop;
pub mod markdown;
mod mcp;
mod mcp_connection;
mod mcp_server;
mod model;
mod notes;
mod ops;
mod picture;
mod sandbox;
#[cfg(feature = "script")]
mod script;
mod settings_tool;
mod skill;
mod subagent;
mod sync_tool;
mod tools;
mod translate;
mod view;

pub use anthropic::{
    ANTHROPIC_URL, ANTHROPIC_VERSION, ClaudeModel, DEFAULT_CLAUDE_MODEL, FALLBACK_BETA,
    parse_claude_reply, wants_fallback,
};
pub use approval::{ApprovalAction, ApprovalError, Approver, authorize, authorize_then};
pub use chat::{
    ChatModel, ChatTransport, LoopbackHttp, SYSTEM_PROMPT, parse_reply, prompt_context,
};
pub use chat_file::{
    ChatMiss, load_chat, load_chat_of, replace_private, save_chat, save_chat_of, write_private,
};
pub use delegate::{
    CHILD_TOOLS, DELEGATE, Delegating, definitions_with_delegate, delegate_definition,
};
pub use draft::{
    ApplyInput, ApplyMode, ApplyResult, DraftError, DraftQuery, DraftTools, FindFont, FollowUp,
    FullSnapshot, MaterialSnapshot, MaterialsSnapshot, Measure, ProjectSnapshot, QueryView,
    RangeSnapshot, Remembered, SegmentDetail, SegmentSnapshot, TextBoxSnapshot, TrackSnapshot,
    request_name,
};
pub use forward::{Forward, Forwarded, ProjectSocket, Wake, YIELD};
pub use r#loop::{LoopError, ToolOutcome, ToolSink, Turn, cap_from_settings, run, run_after};
pub use mcp::{McpClient, McpError, McpTransport};
pub use mcp_connection::{ANSWER_WITHIN, LIST_TOOLS, McpConnection, McpWire};
pub use mcp_server::{MCP_PROTOCOL_VERSION, McpServer, PROJECT_TOOLS};
pub use model::{
    CloudModel, Completion, CompletionRequest, LocalModel, Message, Model, ModelError, ToolCall,
    ToolDefinition, first_sent, shorten_results,
};
pub use ops::{Op, describe as describe_ops, ops};
pub use picture::{PICTURE_LIMIT, Picture, forget_pictures};
pub use sandbox::{
    LocalSandbox, OnlineSandbox, ProcessExecutor, Sandbox, SandboxError, SandboxExecutor,
    SandboxPolicy, SandboxRoute, Switched, route_for,
};
#[cfg(feature = "script")]
pub use script::{run_script, serve_script};
pub use settings_tool::{SettingsTool, SettingsToolError, SettingsView};
pub use skill::{Skill, SkillError, SkillLibrary, SkillPlan, parse_skill_md};
pub use subagent::{Subagent, SubagentError, SubagentResult, allowed_tools, parent_apply};
pub use sync_tool::{MOST_SYNC_CLIPS, SyncAsk, SyncJob, Synced, SyncedClip};
pub use tools::{
    Catalog, Cuts, EXPORT_SIDES, Export, ExportAsk, Frame, HearAsk, Invocation, KeptModel, Media,
    MediaInfo, Packages, Player, RESULT_LIMIT, Registry, SayAsk, SelectAsk, SelectEdge, Selected,
    SoundAsk, Speech, SpeechJob, SpeechPoll, TOOL_NAMES, ToolError, TrackAsk, TrackJob, Tracking,
    assistant_approvals, catalog_answer, is_outside, pending_approvals, run_outside,
    tool_definitions,
};
pub use translate::{
    Line as CaptionLine, MAX_LINE as MAX_TRANSLATED_LINE, TRANSLATE_BATCH, TRANSLATE_PROMPT,
    TranslateError, translate,
};
pub use view::{ask_with_view, typed, view_note};

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use cutlass_model::Draft;
    use cutlass_session::Session;
    use cutlass_settings::Settings;

    use crate::approval::{ApprovalAction, Approver};
    use crate::draft::DraftTools;
    use crate::r#loop::{cap_from_settings, run};
    use crate::mcp::{McpClient, McpError, McpTransport};
    use crate::model::{Completion, LocalModel, Message, ToolCall};
    use crate::sandbox::{Sandbox, SandboxError};
    use crate::settings_tool::SettingsTool;
    use crate::tools::{
        Catalog, Export, HearAsk, Media, MediaInfo, Packages, Player, Registry, Speech, TrackAsk,
        Tracking, tool_definitions,
    };

    struct Temp {
        dir: PathBuf,
    }

    impl Temp {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir =
                std::env::temp_dir().join(format!("cutlass-agent-turn-{}-{n}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Self { dir }
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    struct Host;

    impl Player for Host {
        fn seek(&mut self, _time_us: i64) -> Result<(), String> {
            Ok(())
        }

        fn play(&mut self) -> Result<(), String> {
            Ok(())
        }

        fn pause(&mut self) -> Result<(), String> {
            Ok(())
        }
    }

    impl Media for Host {
        fn probe(&mut self, _path: &str) -> Result<MediaInfo, String> {
            Ok(MediaInfo {
                kind: String::new(),
                duration_us: 0,
                width: 0,
                height: 0,
                streams: Vec::new(),
                animations: Vec::new(),
            })
        }
    }

    impl Speech for Host {
        fn start(&mut self, _ask: &HearAsk) -> Result<String, String> {
            Ok("job".to_owned())
        }

        fn poll(&mut self, _job_id: &str) -> Result<Option<String>, String> {
            Ok(Some(String::new()))
        }
    }

    impl Tracking for Host {
        fn start(&mut self, _ask: &TrackAsk) -> Result<String, String> {
            Ok("track".to_owned())
        }

        fn poll(&mut self, _job_id: &str) -> Result<Option<cutlass_model::TrackPath>, String> {
            Ok(None)
        }

        fn clip_path(
            &self,
            _draft: &Draft,
            _clip: &cutlass_model::SegmentId,
            _path: &cutlass_model::TrackPath,
        ) -> Option<cutlass_model::TrackPath> {
            None
        }
    }

    impl Catalog for Host {
        fn search(&mut self, _query: &str) -> Result<Vec<String>, String> {
            Ok(Vec::new())
        }
    }

    impl Packages for Host {
        fn ensure(&mut self, _package_id: &str) -> Result<(), String> {
            Ok(())
        }
    }

    impl Export for Host {
        fn start(&mut self, _ask: &crate::ExportAsk) -> Result<String, String> {
            Ok("export".to_owned())
        }

        fn poll(&mut self, _job_id: &str) -> Result<Option<String>, String> {
            Ok(None)
        }
    }

    impl Sandbox for Host {
        fn run(&mut self, _source: &str, input_json: &str) -> Result<String, SandboxError> {
            Ok(input_json.to_owned())
        }
    }

    impl Approver for Host {
        fn decide(&mut self, _action: &ApprovalAction) -> bool {
            false
        }
    }

    impl McpTransport for Host {
        fn call(
            &mut self,
            _server_name: &str,
            _tool: &str,
            _arguments: &str,
        ) -> Result<String, McpError> {
            Ok("ok".to_owned())
        }
    }

    #[test]
    fn a_turn_reads_the_draft_through_the_registry() {
        let temp = Temp::new();
        let settings = Settings::default();
        let mut registry = Registry::new(
            DraftTools::new(Session::open(Draft::empty("D"))),
            SettingsTool::open(temp.dir.join("settings.json")).unwrap(),
            Host,
            Host,
            Host,
            Host,
            (Host, Host, Host, Host, McpClient::new(Host), Host),
        );
        let mut model = LocalModel::scripted(vec![
            Completion {
                text: String::new(),
                calls: vec![ToolCall {
                    id: "1".to_owned(),
                    name: "draft.query".to_owned(),
                    arguments: "project".to_owned(),
                }],
                proposed: Vec::new(),
            },
            Completion {
                text: "done".to_owned(),
                calls: Vec::new(),
                proposed: Vec::new(),
            },
        ]);
        let turn = run(
            &mut model,
            &mut registry,
            cap_from_settings(&settings),
            "what is the revision?",
            &tool_definitions(),
        )
        .unwrap();
        assert_eq!(settings.step_cap, 32);
        assert_eq!(turn.rounds, 2);
        assert_eq!(registry.draft.session().revision(), 0);
        let seen = model.seen();
        assert_eq!(seen.len(), 2);
        assert!(seen[1].messages.iter().any(|message| {
            matches!(
                message,
                Message::Tool {
                    name,
                    content,
                    is_error: false,
                    ..
                } if name == "draft.query" && content.contains("revision=0")
            )
        }));
    }
}
