//! A refused request aimed again, so that edits which need a clip of one
//! kind, or a key or a mark that is there, are mostly taken and not mostly
//! refused.

use cutlass_model::{
    Draft, Segment, segment_beats, segment_time_mark, time_mark_items, user_beats,
};
use cutlass_session::{Request, Session};
use serde_json::{Map, Value, json};

use crate::rng::Rng;

/// How many other aims a refused request gets.
const TRIES: usize = 12;

/// The fields that name a clip that is there.
const CLIPS: [&str; 5] = ["segment_id", "source_id", "like", "owner", "clip"];

fn taken(draft: &Draft, request: &Request) -> bool {
    Session::open(draft.clone())
        .apply(0, std::slice::from_ref(request))
        .is_ok()
}

/// `request`, or when `draft` refuses it, one like it on another clip.
pub fn suited(rng: &mut Rng, draft: &Draft, request: Request) -> Request {
    let clips: Vec<&Segment> = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .collect();
    if clips.is_empty() || taken(draft, &request) {
        return request;
    }
    let Ok(Value::Object(fields)) = serde_json::to_value(&request) else {
        return request;
    };
    for _ in 0..TRIES {
        let mut other = fields.clone();
        let Some(clip) = rng.pick(&clips) else {
            break;
        };
        for name in CLIPS {
            let there = other
                .get(name)
                .and_then(Value::as_str)
                .is_some_and(|id| clips.iter().any(|clip| clip.id.as_str() == id));
            if there {
                let id = if name == "segment_id" {
                    clip.id.as_str()
                } else {
                    rng.pick(&clips).map_or("", |clip| clip.id.as_str())
                };
                other.insert(name.to_owned(), json!(id));
            }
        }
        aim(rng, draft, clip, &mut other);
        if let Ok(other) = serde_json::from_value::<Request>(Value::Object(other))
            && taken(draft, &other)
        {
            return other;
        }
    }
    request
}

/// Point the other fields at what `clip` has: a key, a mark, a beat, a
/// mask, a control of its effect.
fn aim(rng: &mut Rng, draft: &Draft, clip: &Segment, fields: &mut Map<String, Value>) {
    let op = fields
        .get("op")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let materials = &draft.materials;
    if fields.contains_key("offset")
        && let Some(key) = rng.pick(&cutlass_model::key_offsets(clip))
    {
        fields.insert("offset".to_owned(), json!(key));
    }
    match op.as_str() {
        "unkey_values" => {
            let names: Vec<&String> = clip
                .common_keyframes
                .iter()
                .map(|group| &group.property_type)
                .collect();
            if let Some(name) = rng.pick(&names) {
                fields.insert("properties".to_owned(), json!([name]));
            }
        }
        "set_keyframe_graph" => {
            fields.remove("properties");
        }
        "remove_time_mark" if fields.get("segment_id").is_some_and(Value::is_string) => {
            let marks = segment_time_mark(materials, clip)
                .map(time_mark_items)
                .unwrap_or_default();
            if let Some(mark) = rng.pick(&marks) {
                let at = clip.target.start.0.saturating_add(mark.start.0);
                fields.insert("start".to_owned(), json!(at));
            }
        }
        "untrack" => {
            let follows = |clip: &&&Segment| {
                materials
                    .video_trackings
                    .iter()
                    .any(|raw| clip.extra_material_refs.contains(&raw.id))
            };
            let clips = draft.tracks.iter().flat_map(|track| &track.segments);
            let clips: Vec<&Segment> = clips.collect();
            let clips: Vec<&&Segment> = clips.iter().filter(follows).collect();
            if let Some(clip) = rng.pick(&clips) {
                fields.insert("segment_id".to_owned(), json!(clip.id));
            }
        }
        "remove_beat" => {
            let beats = segment_beats(materials, clip)
                .map(user_beats)
                .unwrap_or_default();
            if let Some(beat) = rng.pick(&beats) {
                fields.insert("source".to_owned(), json!(beat));
            }
        }
        "edit_mask" | "remove_mask" | "move_mask" => {
            for name in ["index", "from", "to"] {
                if fields.contains_key(name) {
                    fields.insert(name.to_owned(), json!(rng.below(2)));
                }
            }
        }
        "set_effect_control" => {
            let recipe = materials
                .video_effects
                .iter()
                .find(|effect| effect.id == clip.material_id)
                .and_then(|effect| cutlass_effects::recipe(&effect.effect_id));
            if let Some(control) = recipe.and_then(|recipe| rng.pick(&recipe.controls)) {
                let value =
                    f64::from(control.min) + rng.unit() * f64::from(control.max - control.min);
                fields.insert("control".to_owned(), json!(control.id));
                fields.insert("value".to_owned(), json!(value));
            }
        }
        _ => {}
    }
}
