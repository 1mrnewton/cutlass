//! MCP edits use the same draft, revision checks and undo history as draft_apply.
//! A forwarded call resolves the library in the process holding the project.

use std::path::Path;

use cutlass_agent::{ApplyInput, ApplyMode, DraftTools, ToolCall, ToolOutcome};
use cutlass_session::Request;

pub(crate) fn run(draft: &mut DraftTools, settings: &Path, call: &ToolCall) -> Option<ToolOutcome> {
    let handler = match call.name.as_str() {
        "curve.preset" => super::curves::run,
        _ => return None,
    };
    let result = settings
        .parent()
        .and_then(|dir| cutlass_storage::Home::at(dir).ok())
        .ok_or_else(|| "No preset folder for this profile".to_owned())
        .and_then(|home| handler(draft, &home.text_presets_file(), &call.arguments));
    Some(match result {
        Ok(content) => ToolOutcome {
            content,
            is_error: false,
            picture: None,
        },
        Err(error) => super::failed(error),
    })
}

pub(super) fn check(draft: &DraftTools, expected: u64) -> Result<(), String> {
    let current = draft.session().revision();
    if current != expected {
        return Err(format!(
            "Expected revision {expected}, found {current}. Read draft_query again."
        ));
    }
    Ok(())
}

pub(super) fn apply(
    draft: &mut DraftTools,
    expected_revision: u64,
    requests: Vec<Request>,
    dry_run: bool,
) -> Result<String, String> {
    draft
        .apply(ApplyInput {
            expected_revision,
            requests,
            request_id: None,
            mode: if dry_run {
                ApplyMode::DryRun
            } else {
                ApplyMode::Commit
            },
        })
        .map(|r| r.to_string())
        .map_err(|e| e.to_string())
}
