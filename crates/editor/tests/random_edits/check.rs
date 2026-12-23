//! What a draft must be after any edit, and nothing it does not promise.

use std::collections::BTreeSet;
use std::path::Path;

use cutlass_model::{Draft, TrackAttribute, TrackType};
use cutlass_session::MAX_TIMELINE;
use cutlass_store::RepairNote;

/// The first promise `draft` breaks, in words.
pub fn broken(draft: &Draft) -> Option<String> {
    broken_at(draft, "").or_else(|| notes(draft))
}

/// What the store would report on opening it. A blend stored longer than its
/// clips, a curve of one point and a curve point past the clip's ends are
/// taken as sent. A clip that follows
/// another is scaled with it over the same source, and a length at a speed
/// is rounded, so a length that is not its source's at that speed is not a
/// fault either.
fn notes(draft: &Draft) -> Option<String> {
    cutlass_store::repair(draft)
        .iter()
        .find(|note| {
            !matches!(
                note,
                RepairNote::TransitionWindow { .. }
                    | RepairNote::CurveUnused { .. }
                    | RepairNote::SpeedDuration { .. }
                    | RepairNote::SpeedPointOutside { .. }
            )
        })
        .map(|note| format!("the store reports {note:?}"))
}

fn broken_at(draft: &Draft, inside: &str) -> Option<String> {
    let mut ids = BTreeSet::new();
    let mut lanes = BTreeSet::new();
    let mut materials = BTreeSet::new();
    let pools = serde_json::to_value(&draft.materials).ok()?;
    for (pool, items) in pools.as_object()? {
        for item in items.as_array().into_iter().flatten() {
            let id = item
                .get("id")
                .and_then(|id| id.as_str())
                .unwrap_or_default();
            if !id.is_empty() && !materials.insert(id.to_owned()) {
                return Some(format!("{inside}two materials are {id} (one in {pool})"));
            }
        }
    }
    let mut end = 0;
    for track in &draft.tracks {
        if !lanes.insert(track.id.as_str()) {
            return Some(format!("{inside}two lanes are {}", track.id.as_str()));
        }
        let mut last = 0;
        for segment in &track.segments {
            let id = segment.id.as_str();
            let (from, length) = (segment.target.start.0, segment.target.duration.0);
            if !ids.insert(id) {
                return Some(format!("{inside}two clips are {id}"));
            }
            if length <= 0 {
                return Some(format!("{inside}{id} lasts {length}"));
            }
            if from < 0 {
                return Some(format!("{inside}{id} starts at {from}"));
            }
            if from < last {
                return Some(format!(
                    "{inside}{id} starts at {from}, before {last}, the end of the clip before it"
                ));
            }
            last = from.saturating_add(length);
            if last > MAX_TIMELINE {
                return Some(format!("{inside}{id} ends at {last}"));
            }
            if let Some(source) = &segment.source_range
                && (source.start.0 < 0 || source.duration.0 < 0)
            {
                return Some(format!("{inside}{id} plays {source:?} of its source"));
            }
            if draft.materials.get(segment.material_id.as_str()).is_none() {
                return Some(format!(
                    "{inside}{id} plays {}, which is gone",
                    segment.material_id.as_str()
                ));
            }
            for id in &segment.extra_material_refs {
                if draft.materials.get(id.as_str()).is_none() {
                    return Some(format!(
                        "{inside}{} lists {}, which is gone",
                        segment.id.as_str(),
                        id.as_str()
                    ));
                }
            }
        }
        end = end.max(last);
    }
    for track in &draft.tracks {
        for segment in &track.segments {
            if let Some(matte) = &segment.matte
                && !ids.contains(matte.source.as_str())
            {
                return Some(format!(
                    "{inside}{} shows through {}, which is gone",
                    segment.id.as_str(),
                    matte.source.as_str()
                ));
            }
        }
    }
    let mut owners = BTreeSet::new();
    let mut dependents = BTreeSet::new();
    for pair in draft.relationships.iter().flat_map(|links| &links.id_to_id) {
        for id in [&pair.owner, &pair.dependent] {
            if !ids.contains(id.as_str()) {
                return Some(format!(
                    "{inside}a link names {}, which is gone",
                    id.as_str()
                ));
            }
        }
        owners.insert(pair.owner.as_str());
        if !dependents.insert(pair.dependent.as_str()) {
            return Some(format!(
                "{inside}{} follows two clips",
                pair.dependent.as_str()
            ));
        }
    }
    if let Some(both) = owners.intersection(&dependents).next() {
        return Some(format!("{inside}{both} follows a clip and is followed"));
    }
    if inside.is_empty() {
        if draft.duration.0 != end {
            return Some(format!(
                "the project lasts {}, its clips {end}",
                draft.duration.0
            ));
        }
        if let Some(why) = lanes_wrong(draft) {
            return Some(why);
        }
    }
    draft.materials.drafts.iter().find_map(|nest| {
        broken_at(
            nest.draft.as_deref()?,
            &format!("{inside}inside {}: ", nest.id.as_str()),
        )
    })
}

/// One main lane, sound below it and the rest above, and a main lane with
/// the magnet on packed from zero.
fn lanes_wrong(draft: &Draft) -> Option<String> {
    let mains: Vec<usize> = (0..draft.tracks.len())
        .filter(|&at| draft.tracks[at].is_main())
        .collect();
    let [main] = mains[..] else {
        return Some(format!("{} main lanes", mains.len()));
    };
    for (at, track) in draft.tracks.iter().enumerate() {
        if at != main && (track.kind == TrackType::Audio) != (at > main) {
            return Some(format!(
                "lane {} is on the wrong side of main",
                track.id.as_str()
            ));
        }
    }
    let lane = &draft.tracks[main];
    if draft.config.maintrack_adsorb && !lane.attribute.contains(TrackAttribute::LOCK) {
        let mut next = 0;
        for segment in &lane.segments {
            if segment.target.start.0 != next {
                return Some(format!(
                    "{} starts at {}, not {next}, on a packed main lane",
                    segment.id.as_str(),
                    segment.target.start.0
                ));
            }
            next = segment.target.end().0;
        }
    }
    None
}

/// Where `after` first differs from `before`, for a report.
pub fn difference(before: &Draft, after: &Draft) -> String {
    let (Ok(before), Ok(after)) = (serde_json::to_value(before), serde_json::to_value(after))
    else {
        return "one does not write as JSON".to_owned();
    };
    apart(&before, &after, "draft".to_owned())
        .unwrap_or_else(|| "nothing that is written (a value that is not a number?)".to_owned())
}

fn apart(a: &serde_json::Value, b: &serde_json::Value, at: String) -> Option<String> {
    use serde_json::Value;
    match (a, b) {
        (Value::Object(a), Value::Object(b)) => a.keys().chain(b.keys()).find_map(|key| {
            let none = Value::Null;
            apart(
                a.get(key).unwrap_or(&none),
                b.get(key).unwrap_or(&none),
                format!("{at}.{key}"),
            )
        }),
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => x
            .iter()
            .zip(y)
            .enumerate()
            .find_map(|(index, (x, y))| apart(x, y, format!("{at}[{index}]"))),
        _ if a == b => None,
        _ => {
            let short = |value: &Value| value.to_string().chars().take(160).collect::<String>();
            Some(format!("{at}: {} became {}", short(a), short(b)))
        }
    }
}

/// The draft as the store writes and reads it is the same draft.
pub fn unlike_when_read_back(draft: &Draft) -> Option<String> {
    let bytes = match cutlass_store::write_draft(draft) {
        Ok(bytes) => bytes,
        Err(error) => return Some(format!("the draft does not write: {error}")),
    };
    match cutlass_store::parse_draft(&bytes, Path::new("draft")) {
        Err(error) => Some(format!("the written draft does not read: {error}")),
        Ok(read) if read == *draft => None,
        Ok(read) => Some(format!(
            "the written draft reads back different, {}",
            difference(draft, &read)
        )),
    }
}
