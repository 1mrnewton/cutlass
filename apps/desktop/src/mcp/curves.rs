//! My curves on MCP. A point pair is always [time, value] in the unit interval.
//! Values may overshoot. Only the anchors have to advance in time.

use std::path::Path;

use cutlass_agent::{DraftTools, McpServer, ToolSink};
use cutlass_editor::curve;
use cutlass_model::{GraphPoint, Micros, SegmentId};
use cutlass_session::Request;
use serde::Deserialize;
use serde_json::json;

use crate::mcp::preset;
use crate::view::curves::Library;

pub(super) fn register<S: ToolSink>(server: &mut McpServer<S>) {
    server.add_tool("curve.preset",
        "My curves. List names or get points by name. Save a new name from points or from segment_id + offset + property. Apply a name to properties at a key ending an interval. Supply expected_revision for save/apply. For inline edits use draft_apply set_custom_keyframe_graph.",
        json!({
            "type":"object","required":["action"],"additionalProperties":false,
            "properties":{
                "action":{"type":"string","enum":["list","get","save","apply"]},
                "name":{"type":"string","minLength":1,"maxLength":60},
                "expected_revision":{"type":"integer","minimum":0},
                "segment_id":{"type":"string"},
                "offset":{"type":"integer","minimum":1,"description":"End key in microseconds from clip start."},
                "property":{"type":"string","description":"Source key group, e.g. KFTypePositionX."},
                "properties":{"type":"array","items":{"type":"string"},"minItems":1,"uniqueItems":true},
                "points":{"type":"array","minItems":4,"maxItems":301,"items":{"type":"array","items":{"type":"number"},"minItems":2,"maxItems":2},
                    "description":"[0,0], then two handles and an anchor per cubic. End [1,1]. Example [[0,0],[0.2,1.1],[0.6,1],[1,1]]."},
                "dry_run":{"type":"boolean","description":"Preview apply without committing."}
            }
        }));
}

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
enum Action {
    List {},
    Get {
        name: String,
    },
    Save {
        expected_revision: u64,
        name: String,
        points: Option<Vec<[f64; 2]>>,
        segment_id: Option<SegmentId>,
        offset: Option<Micros>,
        property: Option<String>,
    },
    Apply {
        expected_revision: u64,
        name: String,
        segment_id: SegmentId,
        offset: Micros,
        properties: Vec<String>,
        #[serde(default)]
        dry_run: bool,
    },
}

fn shape(input: Vec<[f64; 2]>) -> Result<Vec<GraphPoint>, String> {
    let points: Vec<_> = input
        .into_iter()
        .enumerate()
        .map(|(i, [x, y])| GraphPoint {
            point: cutlass_model::Point {
                x,
                y,
                ..Default::default()
            },
            kind: i64::from(i % 3 != 0),
            ..Default::default()
        })
        .collect();
    if points.len() > 301 || !cutlass_model::editable_graph(&points) {
        return Err("Use [0,0], then two handles and an anchor per cubic, ending at [1,1]. Keep handle x between anchors (100 cubics max).".into());
    }
    Ok(points)
}

pub(super) fn run(draft: &mut DraftTools, styles: &Path, args: &str) -> Result<String, String> {
    let action: Action = serde_json::from_str(args).map_err(|e| e.to_string())?;
    let path = styles.with_file_name("curves.json");
    if path.is_symlink() {
        return Err("The curve library must be a regular file.".into());
    }
    let mut library = Library::open(&path).map_err(|e| e.to_string())?;
    let find = |name: &str| {
        library
            .shapes
            .get(name)
            .ok_or_else(|| format!("Unknown curve {name}"))
    };
    match action {
        Action::List {} => Ok(json!(library.shapes.keys().collect::<Vec<_>>()).to_string()),
        Action::Get { name } => {
            let pairs: Vec<_> = find(&name)?
                .iter()
                .map(|p| [p.point.x, p.point.y])
                .collect();
            Ok(json!({"name":name,"points":pairs}).to_string())
        }
        Action::Save {
            expected_revision,
            name,
            points,
            segment_id,
            offset,
            property,
        } => {
            preset::check(draft, expected_revision)?;
            if name.is_empty()
                || name.trim() != name
                || name.chars().any(char::is_control)
                || name.chars().count() > 60
                || library.shapes.contains_key(&name)
            {
                return Err("Choose a new curve name (1 to 60 characters).".into());
            }
            let points = match (points, segment_id, offset, property) {
                (Some(pairs), None, None, None) => shape(pairs)?,
                (None, Some(id), Some(end), Some(key)) => {
                    let span = curve::spans(draft.session().draft(), &id)
                        .into_iter()
                        .find(|span| span.end == end && span.property == key && !span.missing)
                        .ok_or("No interval ends at that key.")?;
                    let controls = span.graph.map_or_else(curve::straight, |g| g.graph_points);
                    if !cutlass_model::editable_graph(&controls) {
                        return Err("This interval has no editable cubic curve.".into());
                    }
                    controls
                }
                _ => return Err("Give points or segment_id, offset and property.".into()),
            };
            let mut shapes = library.shapes.clone();
            shapes.insert(name.clone(), points);
            library.store(shapes).map_err(|e| e.to_string())?;
            Ok(json!({"saved": name, "revision":expected_revision}).to_string())
        }
        Action::Apply {
            expected_revision,
            name,
            segment_id,
            offset,
            properties,
            dry_run,
        } => {
            preset::check(draft, expected_revision)?;
            let spans = curve::spans(draft.session().draft(), &segment_id);
            let mut start = None;
            for (i, key) in properties.iter().enumerate() {
                let span = spans
                    .iter()
                    .find(|s| s.end == offset && s.property == *key)
                    .ok_or_else(|| format!("No interval ends at {} for {key}.", offset.0))?;
                if properties[..i].contains(key)
                    || start.replace(span.start).is_some_and(|t| t != span.start)
                {
                    return Err("Choose distinct properties with matching key times.".into());
                }
            }
            if start.is_none() {
                return Err("Name at least one property.".into());
            }
            preset::apply(
                draft,
                expected_revision,
                vec![Request::SetCustomKeyframeGraph {
                    segment_id,
                    offset,
                    properties,
                    points: find(&name)?.clone(),
                }],
                dry_run,
            )
        }
    }
}
