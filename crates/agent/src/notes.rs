//! What an applied combo did that the caller may not have meant.
//!
//! A request can be taken and still not do what it reads like: the main
//! track closes its gaps, so a clip lands at another time than asked, and a
//! flat colour fills the canvas at any scale. The answer to `draft.apply`
//! says so, or the caller finds out from the picture.

use cutlass_model::{Draft, MaterialRef, Micros, Segment, SegmentId, Track, TrackAttribute};
use cutlass_session::Request;

/// The most clips one note names.
const NAMED: usize = 12;

/// The notes on `requests`, which left the draft as `draft`.
pub(crate) fn notes(draft: &Draft, requests: &[Request]) -> Vec<String> {
    [moved_by_the_magnet(draft, requests), flat(draft, requests)]
        .into_iter()
        .flatten()
        .collect()
}

/// `items` in one line, the first [`NAMED`] of them and how many more.
fn listed(items: &[String]) -> String {
    let mut line = items[..items.len().min(NAMED)].join(", ");
    if items.len() > NAMED {
        line.push_str(&format!(" and {} more", items.len() - NAMED));
    }
    line
}

/// The clips put on the main track at one time that start at another,
/// because its magnet closes every gap after each request.
fn moved_by_the_magnet(draft: &Draft, requests: &[Request]) -> Option<String> {
    let main = draft.tracks.iter().find(|track| track.is_main())?;
    if !draft.config.maintrack_adsorb || main.attribute.contains(TrackAttribute::LOCK) {
        return None;
    }
    // The last time asked for each clip, in the order they were asked.
    let mut asked: Vec<(&SegmentId, Micros)> = Vec::new();
    for request in requests {
        let (id, start) = match request {
            Request::Place { segment, .. } => (&segment.id, segment.target.start),
            Request::Move {
                segment_id, start, ..
            }
            | Request::AddColor {
                segment_id, start, ..
            } => (segment_id, *start),
            _ => continue,
        };
        asked.push((id, start));
    }
    if asked.is_empty() {
        return None;
    }
    let last: std::collections::HashMap<&SegmentId, Micros> = asked.into_iter().collect();
    let moved: Vec<String> = main
        .segments
        .iter()
        .filter_map(|segment| {
            let start = last.get(&segment.id)?;
            (*start != segment.target.start).then(|| {
                format!(
                    "\"{}\" starts at {} (asked {})",
                    segment.id, segment.target.start.0, start.0
                )
            })
        })
        .collect();
    if moved.is_empty() {
        return None;
    }
    Some(format!(
        "the main track has no gaps while its magnet is on: after each request its clips close up \
         from 0 in start order, so a clip placed later may go in at another time. {}. Place clips \
         in time order with nothing between them, or send set_magnet off first to keep exact times",
        listed(&moved)
    ))
}

/// The flat colour clips a request sized, placed or turned, which draw the
/// same as before.
fn flat(draft: &Draft, requests: &[Request]) -> Option<String> {
    let mut named: Vec<String> = Vec::new();
    for request in requests {
        let id = match request {
            Request::SetScale { segment_id, .. }
            | Request::SetScaleAxes { segment_id, .. }
            | Request::SetPosition { segment_id, .. }
            | Request::SetRotation { segment_id, .. }
            | Request::KeyPose { segment_id, .. } => segment_id,
            Request::KeyValues {
                segment_id, values, ..
            } if values
                .iter()
                .any(|(name, _)| cutlass_model::is_pose_key(name)) =>
            {
                segment_id
            }
            _ => continue,
        };
        let name = format!("\"{id}\"");
        if !named.contains(&name) && find(draft, id).is_some_and(|clip| fills(draft, clip)) {
            named.push(name);
        }
    }
    if named.is_empty() {
        return None;
    }
    Some(format!(
        "a flat colour clip fills the canvas whatever its scale, position or rotation, so these \
         draw as before: {}. Use add_shape for a sized block of colour, or set_space to make the \
         clip a card in 3D",
        listed(&named)
    ))
}

fn find<'a>(draft: &'a Draft, id: &SegmentId) -> Option<&'a Segment> {
    let clips = |track: &'a Track| track.segments.iter();
    draft
        .tracks
        .iter()
        .flat_map(clips)
        .find(|clip| &clip.id == id)
}

/// Whether `clip` is a colour clip that is not a card in 3D.
fn fills(draft: &Draft, clip: &Segment) -> bool {
    !clip.clip.space.on
        && matches!(
            draft.materials.get(clip.material_id.as_str()),
            Some(MaterialRef::Color(_))
        )
}

#[cfg(test)]
mod tests {
    use cutlass_model::Draft;
    use cutlass_session::{Request, Session};

    use super::notes;

    /// The notes on `json`, sent to a project with one ten-second video.
    fn noted(json: &str) -> (Session, Vec<String>) {
        let mut session = Session::open(Draft::empty("notes"));
        let import = r#"[{"op":"import","medium":{"video":{"id":"m","type":"video","path":"/m.mp4","width":1920,"height":1080,"duration":10000000}}}]"#;
        let import: Vec<Request> = serde_json::from_str(import).unwrap();
        session.apply(0, &import).unwrap();
        let requests: Vec<Request> = serde_json::from_str(json).unwrap();
        session.apply(1, &requests).unwrap();
        let notes = notes(session.draft(), &requests);
        (session, notes)
    }

    fn place(id: &str, start: i64) -> String {
        format!(
            r#"{{"op":"place","track_id":"main","segment":{{"id":"{id}","material_id":"m","target_timerange":{{"start":{start},"duration":1000000}}}}}}"#
        )
    }

    fn batch(requests: &[String]) -> String {
        format!("[{}]", requests.join(","))
    }

    #[test]
    fn clips_the_main_track_moved_are_named_with_their_times() {
        // Shots with gaps of a clip's length between them, then the clips
        // for the gaps, come out as planned, and nothing is said.
        let shots = [
            place("s1", 0),
            place("s2", 2_000_000),
            place("s3", 4_000_000),
        ];
        let gaps = [place("g1", 1_000_000), place("g2", 3_000_000)];
        let (session, said) = noted(&batch(&[&shots[..], &gaps[..]].concat()));
        let order: Vec<&str> = session.draft().tracks[0]
            .segments
            .iter()
            .map(|clip| clip.id.as_str())
            .collect();
        assert_eq!(order, ["s1", "g1", "s2", "g2", "s3"]);
        assert!(said.is_empty(), "{said:?}");

        // With a longer gap the second shot closes up past the clip meant
        // to go before it.
        let late = [
            place("s1", 0),
            place("s2", 3_000_000),
            place("g1", 2_000_000),
        ];
        let (session, late) = noted(&batch(&late));
        let order: Vec<&str> = session.draft().tracks[0]
            .segments
            .iter()
            .map(|clip| clip.id.as_str())
            .collect();
        assert_eq!(order, ["s1", "s2", "g1"], "asked before s2, landed after");
        assert_eq!(late.len(), 1);
        assert!(
            late[0].contains("\"s2\" starts at 1000000 (asked 3000000)"),
            "{late:?}"
        );
        assert!(late[0].contains("set_magnet off"), "{late:?}");
    }

    #[test]
    fn clips_where_they_were_asked_say_nothing() {
        let in_order = [place("s1", 0), place("s2", 1_000_000)];
        assert!(noted(&batch(&in_order)).1.is_empty());
        let off = [
            r#"{"op":"set_magnet","on":false}"#.to_owned(),
            place("s2", 3_000_000),
            place("s1", 0),
        ];
        assert!(noted(&batch(&off)).1.is_empty());
        // Another lane keeps its gaps.
        let over = [
            r#"{"op":"insert_track","track_id":"over","kind":"video"}"#.to_owned(),
            place("o", 3_000_000).replace("\"main\"", "\"over\""),
        ];
        assert!(noted(&batch(&over)).1.is_empty());
    }

    #[test]
    fn a_long_list_is_cut() {
        let late: Vec<String> = (0..20)
            .map(|n| place(&format!("c{n}"), 1_000_000 + n * 1_500_000))
            .collect();
        let (_, said) = noted(&batch(&late));
        assert!(said[0].contains(" and 8 more."), "{said:?}");
        assert_eq!(said[0].matches("starts at").count(), 12);
    }

    #[test]
    fn a_flat_colour_that_is_sized_says_it_fills_the_canvas() {
        let color = r##"{"op":"add_color","track_id":"back","segment_id":"border","material_id":"c","start":0,"duration":1000000,"color":"#ffffff"}"##;
        let scale = r#"{"op":"set_scale","segment_id":"border","scale":0.5}"#;
        let card = r#"{"op":"set_space","segment_id":"border","on":true,"z":0.0,"rotation_x":0.0,"rotation_y":0.0}"#;
        let (_, said) = noted(&batch(&[color.to_owned(), scale.to_owned()]));
        assert_eq!(said.len(), 1);
        assert!(said[0].contains("\"border\"") && said[0].contains("add_shape"));
        // A card in 3D takes its scale, and a plain one untouched is fine.
        let in_3d = [color, scale, card].map(str::to_owned);
        assert!(noted(&batch(&in_3d)).1.is_empty());
        assert!(noted(&batch(&[color.to_owned()])).1.is_empty());
    }
}
