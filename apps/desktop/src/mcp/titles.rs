//! Complete title clips, using the same shelf and placement planner as a drop.

use std::path::Path;

use cutlass_agent::{DraftTools, McpServer, ToolSink};
use cutlass_editor::{FreshIds, title_clip::TitleClip};
use cutlass_model::{Micros, SegmentId, TrackId};
use cutlass_session::Request;
use serde::Deserialize;
use serde_json::json;

use crate::mcp::preset;
use crate::view::titles::{location, scan, store};

pub(super) fn register<S: ToolSink>(server: &mut McpServer<S>) {
    server.add_tool("title.preset",
        "Animated titles in Text > My presets. List, inspect, save a text segment or insert an independent copy. Use folder + name. Save and insert require expected_revision. Insert returns segment_id for further edits. Times in microseconds.",
        json!({
            "type":"object","required":["action"],"additionalProperties":false,
            "properties":{
                "action":{"type":"string","enum":["list","inspect","save","insert"]},
                "folder":{"type":"string","description":"One folder name. Optional filter for list."},
                "name":{"type":"string","description":"Preset name without extension. Save never replaces an existing name."},
                "expected_revision":{"type":"integer","minimum":0},
                "segment_id":{"type":"string","description":"Source title for save."},
                "start":{"type":"integer","minimum":0,"description":"Required timeline position for insert."},
                "duration":{"type":"integer","minimum":1,"description":"Omit for original timing. Changing length scales all keys and animations."},
                "track_id":{"type":"string","description":"Optional existing text lane. Omit for automatic placement."},
                "content":{"type":"string","description":"Replacement words for this copy only."},
                "dry_run":{"type":"boolean","description":"Preview insertion without committing."}
            }
        }));
}

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
enum Action {
    List {
        folder: Option<String>,
    },
    Inspect {
        folder: String,
        name: String,
    },
    Save {
        expected_revision: u64,
        folder: String,
        name: String,
        segment_id: SegmentId,
    },
    Insert {
        expected_revision: u64,
        folder: String,
        name: String,
        start: Micros,
        duration: Option<Micros>,
        track_id: Option<TrackId>,
        content: Option<String>,
        #[serde(default)]
        dry_run: bool,
    },
}

pub(super) fn run(draft: &mut DraftTools, styles: &Path, args: &str) -> Result<String, String> {
    let action: Action = serde_json::from_str(args).map_err(|e| e.to_string())?;
    let root = styles.with_file_name("Titles");
    if root.is_symlink() {
        return Err("The title library must be a regular directory.".into());
    }
    let load = |folder: &str, name: &str| -> Result<TitleClip, String> {
        let path = location(&root, folder, name).map_err(|e| e.to_string())?;
        if !path.symlink_metadata().is_ok_and(|m| m.is_file()) {
            return Err("No such title. Use list for folder and name.".into());
        }
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        serde_json::from_slice(&bytes).map_err(|e| e.to_string())
    };
    match action {
        Action::List { folder } => {
            let names: Vec<_> = scan(&root)
                .map_err(|e| e.to_string())?
                .into_iter()
                .filter(|(group, _)| folder.as_ref().is_none_or(|f| group == f))
                .map(|(folder, name)| json!({"folder":folder,"name":name}))
                .collect();
            Ok(json!(names).to_string())
        }
        Action::Inspect { folder, name } => {
            let title = load(&folder, &name)?;
            Ok(json!({"folder":folder,"name":name,"duration":title.duration().0,"keys":title.key_count()}).to_string())
        }
        Action::Save {
            expected_revision,
            folder,
            name,
            segment_id,
        } => {
            preset::check(draft, expected_revision)?;
            let title = TitleClip::capture(draft.session().draft(), &segment_id)
                .map_err(|_| "Choose an existing, unlocked text clip with its materials.")?;
            store(&root, &folder, &name, &title).map_err(|e| e.to_string())?;
            Ok(json!({"saved":name,"folder":folder,"duration":title.duration().0,"keys":title.key_count(),"revision":expected_revision}).to_string())
        }
        Action::Insert {
            expected_revision,
            folder,
            name,
            start,
            duration,
            track_id,
            content,
            dry_run,
        } => {
            preset::check(draft, expected_revision)?;
            let title = load(&folder, &name)?;
            let duration = duration.unwrap_or_else(|| title.duration());
            if start.0 < 0 || duration.0 <= 0 || start.0.checked_add(duration.0).is_none() {
                return Err("Use a nonnegative start and a positive duration that fits.".into());
            }
            let project = draft.session().draft();
            let mut ids = FreshIds::new(project, 0);
            let mut fresh = |prefix: &str| ids.make(prefix);
            let (mut requests, id) = match track_id {
                Some(track) => title.place(project, start, duration, Some(track), &mut fresh),
                None => title.insert(project, start, duration, &mut fresh),
            }
            .map_err(|_| "Cannot place this title. Check the lane, key spacing and duration.")?;
            if let Some(content) = content {
                if content.trim().is_empty() {
                    return Err("Replacement text cannot be blank.".into());
                }
                requests.push(Request::SetTextContent {
                    segment_id: id.clone(),
                    content,
                });
            }
            let result = preset::apply(draft, expected_revision, requests, dry_run)?;
            Ok(format!(
                "{result}\nsegment_id={} duration={}",
                id.as_str(),
                duration.0
            ))
        }
    }
}
