//! The patch between two drafts, without writing out what they share.
//!
//! [`diff`](crate::patch::diff) works on whole values, and writing two long
//! drafts as JSON to find one moved slider costs far more than the change.
//! Here the long lists, the clips of each row and the pools their materials
//! are in, are compared item by item as they are held, and only the items
//! that differ are written. The patch is the one `diff` gives, op for op.

use std::collections::HashMap;

use cutlass_model::{Draft, Track};
use serde::Serialize;
use serde_json::Value;

use crate::patch::{Op, Part, Patch, changes, diff};

/// The changes of a list, for the path it is at.
struct Listed {
    at: Vec<Part>,
    ops: Vec<Op>,
}

/// Each id of `items` and its place; `None` when one comes twice or there
/// are no items. Such a list is left to `diff`.
fn places<T>(items: &[T], id: fn(&T) -> &str) -> Option<HashMap<&str, usize>> {
    let places: HashMap<&str, usize> = items
        .iter()
        .enumerate()
        .map(|(place, item)| (id(item), place))
        .collect();
    (!items.is_empty() && places.len() == items.len()).then_some(places)
}

#[cfg(test)]
thread_local! {
    /// List items written as JSON on this thread.
    static WRITTEN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// One list item as JSON.
fn written<T: Serialize>(item: &T) -> Result<Value, serde_json::Error> {
    #[cfg(test)]
    WRITTEN.with(|count| count.set(count.get() + 1));
    serde_json::to_value(item)
}

/// What `changes` finds between the lists `from` and `to` at `at`; `None`
/// when the lists are left to `diff`.
fn list_changes<T: PartialEq + Serialize>(
    from: &[T],
    to: &[T],
    id: fn(&T) -> &str,
    mut at: Vec<Part>,
) -> Result<Option<Listed>, serde_json::Error> {
    let (Some(places_from), Some(_)) = (places(from, id), places(to, id)) else {
        return Ok(None);
    };
    let mut ops = Vec::new();
    for item in to {
        let old = places_from.get(id(item)).map(|place| &from[*place]);
        if old == Some(item) {
            continue;
        }
        let value = written(item)?;
        at.push(Part::Id {
            id: id(item).to_owned(),
        });
        match old {
            Some(old) => changes(&written(old)?, &value, &mut at, &mut ops),
            None => ops.push(Op::Set {
                at: at.clone(),
                to: value,
            }),
        }
        at.pop();
    }
    if !from.iter().map(id).eq(to.iter().map(id)) {
        ops.push(Op::Order {
            at: at.clone(),
            ids: to.iter().map(|item| id(item).to_owned()).collect(),
        });
    }
    Ok(Some(Listed { at, ops }))
}

/// Put `stand_in` at `name` of the object `value`.
fn stand_in(value: Option<&mut Value>, name: &str, stand_in: Value) {
    if let Some(object) = value.and_then(Value::as_object_mut) {
        object.insert(name.to_owned(), stand_in);
    }
}

/// The patch that turns `from` into `to`, both written as JSON; `None` when
/// they are equal.
pub(crate) fn diff_drafts(from: &Draft, to: &Draft) -> Result<Option<Patch>, serde_json::Error> {
    // What is left of each draft once the lists compared here are taken
    // out. A list that changed is stood in for by two unlike values, so
    // `diff` puts one op where the list's own ops go.
    let (mut from_rest, mut to_rest) = (from.clone(), to.clone());
    let mut pools: Vec<(&str, Listed)> = Vec::new();
    macro_rules! compare_pools {
        ($($pool:ident)*) => {
            $(
                let at = vec![
                    Part::Key("materials".to_owned()),
                    Part::Key(stringify!($pool).to_owned()),
                ];
                let (old, new) = (&from.materials.$pool, &to.materials.$pool);
                if let Some(listed) = list_changes(old, new, |item| item.id.as_str(), at)? {
                    from_rest.materials.$pool.clear();
                    to_rest.materials.$pool.clear();
                    if !listed.ops.is_empty() {
                        pools.push((stringify!($pool), listed));
                    }
                }
            )*
        };
    }
    // The pools that grow with the clips. One not named here is compared
    // by `diff`.
    compare_pools!(
        videos audios texts speeds audio_fades transitions material_animations canvases drafts
        effects stickers beats common_mask chromas placeholders placeholder_infos hsl video_effects
        shapes material_colors sound_channel_mappings vocal_separations
    );
    // A row's place in each draft, and its clips' changes.
    let mut rows: Vec<(usize, usize, Listed)> = Vec::new();
    let track_id: fn(&Track) -> &str = |track| track.id.as_str();
    if let (Some(from_rows), Some(_)) =
        (places(&from.tracks, track_id), places(&to.tracks, track_id))
    {
        for (new, track) in to.tracks.iter().enumerate() {
            let Some(&old) = from_rows.get(track_id(track)) else {
                continue;
            };
            let at = vec![
                Part::Key("tracks".to_owned()),
                Part::Id {
                    id: track_id(track).to_owned(),
                },
                Part::Key("segments".to_owned()),
            ];
            let clips = &from.tracks[old].segments;
            if let Some(listed) = list_changes(clips, &track.segments, |clip| clip.id.as_str(), at)?
            {
                from_rest.tracks[old].segments.clear();
                to_rest.tracks[new].segments.clear();
                if !listed.ops.is_empty() {
                    rows.push((old, new, listed));
                }
            }
        }
    }
    let mut from_value = serde_json::to_value(&from_rest)?;
    let mut to_value = serde_json::to_value(&to_rest)?;
    let mut lists = Vec::with_capacity(pools.len() + rows.len());
    for (pool, listed) in pools {
        stand_in(from_value.get_mut("materials"), pool, Value::Null);
        stand_in(to_value.get_mut("materials"), pool, Value::Bool(true));
        lists.push(listed);
    }
    for (old, new, listed) in rows {
        let row = |value: &mut Value, place: usize, stands: Value| {
            let row = value.get_mut("tracks").and_then(|rows| rows.get_mut(place));
            stand_in(row, "segments", stands);
        };
        row(&mut from_value, old, Value::Null);
        row(&mut to_value, new, Value::Bool(true));
        lists.push(listed);
    }
    let Some(Patch(rest)) = diff(&from_value, &to_value) else {
        return Ok(None);
    };
    let mut ops = Vec::with_capacity(rest.len());
    for op in rest {
        let listed = match &op {
            Op::Set { at, .. } => lists.iter_mut().find(|listed| listed.at == *at),
            _ => None,
        };
        match listed {
            Some(listed) => ops.append(&mut listed.ops),
            None => ops.push(op),
        }
    }
    Ok(Some(Patch(ops)))
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Draft, MaterialVideo, Micros, Segment, TimeRange, Track};

    use super::{WRITTEN, diff_drafts};
    use crate::patch::{apply, diff};
    use crate::{Request, Session};

    /// What a change to a draft is called, and the change.
    type Change = (&'static str, fn(&mut Draft));

    /// Both ways between `a` and `b`, the patch is the one the whole
    /// values give, op for op, and it turns one into the other.
    fn same_patch(a: &Draft, b: &Draft) {
        for (from, to) in [(a, b), (b, a)] {
            let (from_value, to_value) = (
                serde_json::to_value(from).unwrap(),
                serde_json::to_value(to).unwrap(),
            );
            let patch = diff_drafts(from, to).unwrap();
            assert_eq!(patch, diff(&from_value, &to_value));
            let mut value = from_value;
            if let Some(patch) = &patch {
                apply(&mut value, patch).unwrap();
            }
            assert_eq!(value, to_value);
        }
    }

    fn clip(id: &str, start: i64) -> Segment {
        Segment::new(id, "v", TimeRange::new(start, 1_000_000))
    }

    fn draft() -> Draft {
        let mut draft = Draft::empty("D");
        for id in ["v", "w", "x"] {
            draft.materials.videos.push(MaterialVideo::new(id));
        }
        for (place, id) in ["a", "b", "c", "d"].into_iter().enumerate() {
            draft.tracks[0]
                .segments
                .push(clip(id, place as i64 * 1_000_000));
        }
        let mut row = Track::main("over");
        row.segments.push(clip("e", 0));
        draft.tracks.push(row);
        draft
    }

    #[test]
    fn a_patch_between_drafts_is_the_one_their_whole_values_give() {
        let changes: &[Change] = &[
            ("nothing", |_| {}),
            ("a name", |d| d.name = "Trip".to_owned()),
            ("a clip", |d| d.tracks[0].segments[1].clip.alpha = 0.1 + 0.2),
            ("a clip gone", |d| {
                d.tracks[0].segments.remove(1);
            }),
            ("a clip more", |d| {
                d.tracks[0].segments.insert(1, clip("n", 9_000_000));
            }),
            ("clips swapped", |d| d.tracks[0].segments.swap(0, 3)),
            ("a clip on another row", |d| {
                let moved = d.tracks[0].segments.remove(2);
                d.tracks[1].segments.push(moved);
            }),
            ("a row emptied", |d| d.tracks[1].segments.clear()),
            ("rows swapped", |d| d.tracks.swap(0, 1)),
            ("a row gone", |d| {
                d.tracks.remove(1);
            }),
            ("rows of one id", |d| {
                d.tracks[1].id = d.tracks[0].id.clone();
                d.tracks[1].segments[0].clip.alpha = 0.5;
            }),
            ("clips of one id", |d| {
                d.tracks[0].segments[3].id = "a".into();
                d.tracks[0].segments[2].clip.alpha = 0.5;
            }),
            ("a material", |d| {
                d.materials.videos[1].path = "w.mp4".to_owned()
            }),
            ("a material and a clip and a name", |d| {
                d.materials.videos[1].path = "w.mp4".to_owned();
                d.tracks[0].segments[0].clip.alpha = 0.5;
                d.tracks[1].segments[0].clip.alpha = 0.5;
                d.name = "Trip".to_owned();
                d.duration = Micros(5);
            }),
            ("materials emptied", |d| d.materials.videos.clear()),
            ("materials of one id", |d| {
                d.materials.videos[2].id = "v".into();
                d.materials.videos[1].path = "w.mp4".to_owned();
            }),
            ("a number that is none", |d| {
                d.tracks[0].segments[1].clip.alpha = f64::NAN;
            }),
            ("a zero below none", |d| {
                d.tracks[0].segments[1].clip.rotation = -0.0;
            }),
            ("a key not known", |d| {
                d.rest
                    .insert("future".to_owned(), serde_json::json!({"a": [1]}));
            }),
        ];
        let base = draft();
        for (name, change) in changes {
            println!("{name}");
            let mut changed = base.clone();
            change(&mut changed);
            same_patch(&base, &changed);
            // And from a draft that was changed before.
            for (_, second) in changes {
                let mut twice = changed.clone();
                if twice.tracks.len() > 1
                    && twice.tracks[0].segments.len() == 4
                    && !twice.tracks[1].segments.is_empty()
                    && twice.materials.videos.len() == 3
                {
                    second(&mut twice);
                    same_patch(&changed, &twice);
                }
            }
        }
    }

    #[test]
    fn a_change_to_one_clip_of_a_long_project_writes_that_clip_alone() {
        let mut long = draft();
        for place in 0..500 {
            let id = format!("more{place}");
            long.materials.videos.push(MaterialVideo::new(id.as_str()));
            long.tracks[0]
                .segments
                .push(clip(&id, (place + 4) * 1_000_000));
        }
        let mut session = Session::open(long);
        session
            .apply(
                0,
                &[Request::SetOpacity {
                    segment_id: "more250".into(),
                    opacity: 0.5,
                }],
            )
            .unwrap();
        WRITTEN.set(0);
        let saved = session.history_to_save().to_value(session.draft()).unwrap();
        assert_eq!(saved["undo"].as_array().unwrap().len(), 1);
        assert_eq!(WRITTEN.get(), 2, "the clip before and after");
    }

    #[test]
    fn edits_of_titles_and_compound_clips_give_the_same_patches() {
        let mut session = Session::open(draft());
        let title = |id: &str, start: i64| Request::AddText {
            track_id: "titles".into(),
            segment_id: id.into(),
            material_id: format!("{id}-text").into(),
            start: Micros(start),
            duration: Micros(1_000_000),
            content: "Hi".to_owned(),
            face: "Inter[opsz,wght].ttf".to_owned(),
        };
        let dim = |id: &str| Request::SetOpacity {
            segment_id: id.into(),
            opacity: 0.3,
        };
        let steps = [
            vec![title("t1", 0), title("t2", 2_000_000)],
            vec![dim("t1")],
            vec![Request::CreateCompound {
                segment_ids: vec!["a".into(), "t1".into()],
                segment_id: "group".into(),
                material_id: "group-draft".into(),
            }],
            vec![dim("group"), dim("t2")],
            vec![Request::Ungroup {
                segment_id: "group".into(),
            }],
        ];
        let mut drafts = vec![session.draft().clone()];
        for requests in &steps {
            session.apply(session.revision(), requests).unwrap();
            drafts.push(session.draft().clone());
        }
        for a in &drafts {
            for b in &drafts {
                same_patch(a, b);
            }
        }
    }
}
