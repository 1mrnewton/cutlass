//! The sound of a multi-camera clip, to be heard: which stretches of which
//! files one cut of it plays, and when.
//!
//! A cut has no file of its own. It plays the rows its angles choose, so
//! each stretch of a file under it is heard as a clip would be, and the
//! words are put on the cut's clock.

use cutlass_model::{
    Draft, MaterialRef, Micros, PlayedRows, Segment, SegmentId, TimeRange, WordColumns,
};

use crate::captions::{HeardClip, HeardMiss, heard_clip};

/// What a clip sounds: the clip itself, on the timeline, and each stretch of
/// a file it plays. A picture or a sound plays one, its own; a multi-camera
/// clip one for every take of the angle heard under it.
#[derive(Clone, Debug, PartialEq)]
pub struct HeardSound {
    /// The clip the words belong to. A multi-camera clip has no file, so
    /// its `path` is empty.
    pub clip: HeardClip,
    /// The files heard, in the order they play.
    pub parts: Vec<HeardClip>,
}

impl From<HeardClip> for HeardSound {
    /// A clip that plays its own file.
    fn from(clip: HeardClip) -> Self {
        Self {
            parts: vec![clip.clone()],
            clip,
        }
    }
}

/// How far apart two stretches may be and still be one: what rounding to
/// the microsecond moves an edge by.
const TOUCHING_US: i64 = 5;

/// The sound of clip `segment_id`: [`heard_clip`]'s, or for a multi-camera
/// clip that of the angle heard under it.
///
/// # Errors
///
/// As [`heard_clip`]; a multi-camera clip that sounds nothing is
/// [`HeardMiss::NoSound`].
pub fn heard_sound(draft: &Draft, segment_id: &SegmentId) -> Result<HeardSound, HeardMiss> {
    let miss = match heard_clip(draft, segment_id) {
        Ok(clip) => return Ok(clip.into()),
        Err(miss) => miss,
    };
    let segment = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == segment_id)
        .ok_or(miss)?;
    let Some(MaterialRef::Draft(material)) = draft.materials.get(segment.material_id.as_str())
    else {
        return Err(miss);
    };
    let Some(inside) = material
        .draft
        .as_deref()
        .filter(|_| material.multicam.is_some())
    else {
        return Err(miss);
    };
    let clip = HeardClip {
        source_id: segment_id.clone(),
        path: String::new(),
        range: segment
            .source_range
            .clone()
            .filter(|range| range.duration.0 > 0)
            .unwrap_or_else(|| TimeRange::new(0, segment.target.duration.0)),
        reverse: segment.reverse,
        speed_holds: true,
        target: segment.target.clone(),
    };
    let rows = PlayedRows::of(material, segment);
    let mut parts: Vec<HeardClip> = inside
        .tracks
        .iter()
        .filter(|row| rows.heard(row))
        .flat_map(|row| &row.segments)
        .filter(|take| take.visible)
        .filter_map(|take| part(inside, take, &clip))
        .collect();
    if parts.is_empty() {
        return Err(HeardMiss::NoSound);
    }
    parts.sort_by_key(|part| part.target.start);
    Ok(HeardSound { clip, parts })
}

/// The stretch of `take`'s file that `cut` plays of it, `take` being a clip
/// of `inside`, the draft `cut` plays. `None` when it plays none.
fn part(inside: &Draft, take: &Segment, cut: &HeardClip) -> Option<HeardClip> {
    if let Some(MaterialRef::Video(video)) = inside.materials.get(take.material_id.as_str())
        && video.has_sound_separated
    {
        return None;
    }
    let file = heard_clip(inside, &take.id).ok()?;
    let from = cut.range.start.max(take.target.start);
    let to = cut.range.end().min(take.target.end());
    if to <= from {
        return None;
    }
    let across = |from: Micros, to: Micros, clock: &TimeRange, onto: &TimeRange, back: bool| {
        // How far into `clock` the stretch begins, from its end when what
        // plays there runs backwards.
        let into = if back {
            clock.end().0 - to.0
        } else {
            from.0 - clock.start.0
        };
        let start = scaled(into, clock, onto)?;
        let end = scaled(into + (to.0 - from.0), clock, onto)?;
        Some(TimeRange::new(
            onto.start.0.checked_add(start)?,
            end - start,
        ))
    };
    let range = across(from, to, &take.target, &file.range, file.reverse)?;
    let target = across(from, to, &cut.range, &cut.target, cut.reverse)?;
    (range.duration.0 > 0 && target.duration.0 > 0).then(|| HeardClip {
        source_id: cut.source_id.clone(),
        path: file.path,
        range,
        reverse: file.reverse != cut.reverse,
        speed_holds: true,
        target,
    })
}

/// `value` microseconds of `clock` in microseconds of `onto`, which it
/// plays end to end.
fn scaled(value: i64, clock: &TimeRange, onto: &TimeRange) -> Option<i64> {
    if clock.duration.0 <= 0 {
        return None;
    }
    let value = i128::from(value) * i128::from(onto.duration.0) / i128::from(clock.duration.0);
    i64::try_from(value).ok()
}

/// `parts` in the order they play, with those that run on from one another
/// in one file made one. A recorder heard under thirty cuts is one stretch
/// of sound: heard cut by cut, a word on every cut would be split in two.
/// The one that is left has the first one's `source_id`.
#[must_use]
pub fn run_on(mut parts: Vec<HeardClip>) -> Vec<HeardClip> {
    parts.sort_by_key(|part| part.target.start);
    let mut joined: Vec<HeardClip> = Vec::with_capacity(parts.len());
    for part in parts {
        // Rows can sound at once, so the one it runs on from need not be
        // the last.
        let before = joined.iter_mut().rev().find(|last| runs_on(last, &part));
        if let Some(last) = before {
            last.range.duration = Micros(part.range.end().0 - last.range.start.0);
            last.target.duration = Micros(part.target.end().0 - last.target.start.0);
        } else {
            joined.push(part);
        }
    }
    joined
}

/// Whether `next` plays on from where `last` stops, in the file and on the
/// timeline, at the same speed.
fn runs_on(last: &HeardClip, next: &HeardClip) -> bool {
    let touching = |a: Micros, b: Micros| (a.0 - b.0).abs() <= TOUCHING_US;
    // One microsecond of the timeline in `last`, against `next`.
    let speed = |clip: &HeardClip| {
        #[expect(clippy::cast_precision_loss, reason = "a clip is under 2^52 us")]
        let speed = clip.range.duration.0 as f64 / clip.target.duration.0 as f64;
        speed
    };
    last.path == next.path
        && !last.reverse
        && !next.reverse
        && last.speed_holds
        && next.speed_holds
        && touching(last.range.end(), next.range.start)
        && touching(last.target.end(), next.target.start)
        && (speed(last) - speed(next)).abs() < 1.0e-3
}

/// The words of `sound`'s parts, each on its own part's clock, on the clock
/// of the whole clip, in the order they are said.
#[must_use]
pub fn words_of_parts(sound: &HeardSound, heard: Vec<(usize, WordColumns)>) -> WordColumns {
    let mut words: Vec<(i64, i64, String)> = Vec::new();
    let mut rest = None;
    for (at, columns) in heard {
        let Some(part) = sound.parts.get(at) else {
            continue;
        };
        let later = (part.target.start.0 - sound.clip.target.start.0) / 1_000;
        let times = columns.start_time.iter().zip(&columns.end_time);
        for ((start, end), text) in times.zip(columns.text) {
            words.push((start + later, end + later, text));
        }
        rest.get_or_insert(columns.rest);
    }
    words.sort_by_key(|(start, end, _)| (*start, *end));
    let mut all = WordColumns {
        rest: rest.unwrap_or_default(),
        ..WordColumns::default()
    };
    for (start, end, text) in words {
        all.start_time.push(start);
        all.end_time.push(end);
        all.text.push(text);
    }
    all
}

#[cfg(test)]
pub(crate) mod tests {
    use cutlass_model::{Angle, MaterialAudio, MaterialDraft, Multicam, Track, TrackType};

    use super::*;

    /// A multi-camera clip of a camera from 0 and a recorder from 2 s,
    /// whose file is heard from its first second, cut at 4 s and at 6 s of
    /// 10 and set 1 s into the timeline.
    pub(crate) fn draft(follow: bool) -> Draft {
        let mut inside = Draft::empty("inside");
        inside.tracks.clear();
        for (id, start, from) in [("camera", 0, 0), ("recorder", 2_000_000, 1_000_000)] {
            inside.materials.audios.push(MaterialAudio {
                id: id.into(),
                path: format!("/{id}.wav"),
                duration: Micros(20_000_000),
                ..MaterialAudio::default()
            });
            let length = 10_000_000 - start;
            let mut take = Segment::new(id, id, TimeRange::new(start, length));
            take.source_range = Some(TimeRange::new(from, length));
            let mut row = Track::main(format!("row-{id}").as_str());
            row.kind = TrackType::Audio;
            row.segments = vec![take];
            inside.tracks.push(row);
        }
        let angle = |id: &str, row: &str| Angle {
            id: id.to_owned(),
            track: row.into(),
            ..Angle::default()
        };
        let mut draft = Draft::empty("draft");
        draft.materials.drafts.push(MaterialDraft {
            id: "cam".into(),
            draft: Some(Box::new(inside)),
            multicam: Some(Multicam {
                angles: vec![angle("a", "row-camera"), angle("b", "row-recorder")],
                sound: Some("b".to_owned()),
                follow,
                ..Multicam::default()
            }),
            ..MaterialDraft::default()
        });
        let edges = [0, 4_000_000, 6_000_000, 10_000_000];
        for (at, edge) in edges.windows(2).enumerate() {
            let (from, length) = (edge[0], edge[1] - edge[0]);
            let mut cut = Segment::new(
                format!("cut-{at}").as_str(),
                "cam",
                TimeRange::new(1_000_000 + from, length),
            );
            cut.source_range = Some(TimeRange::new(from, length));
            draft.tracks[0].segments.push(cut);
        }
        draft
    }

    fn places(parts: &[HeardClip]) -> Vec<(&str, i64, i64, i64)> {
        parts
            .iter()
            .map(|part| {
                (
                    part.path.as_str(),
                    part.range.start.0,
                    part.target.start.0,
                    part.target.duration.0,
                )
            })
            .collect()
    }

    #[test]
    fn a_cut_is_heard_from_the_kept_angles_file_where_it_plays() {
        let draft = draft(false);
        assert_eq!(
            heard_clip(&draft, &"cut-0".into()),
            Err(HeardMiss::NotHeard)
        );
        // The recorder starts 2 s into the first cut.
        let first = heard_sound(&draft, &"cut-0".into()).unwrap();
        assert_eq!(first.clip.source_id, SegmentId::new("cut-0"));
        assert_eq!(first.clip.target, TimeRange::new(1_000_000, 4_000_000));
        assert_eq!(
            places(&first.parts),
            [("/recorder.wav", 1_000_000, 3_000_000, 2_000_000)]
        );
        let last = heard_sound(&draft, &"cut-2".into()).unwrap();
        assert_eq!(
            places(&last.parts),
            [("/recorder.wav", 5_000_000, 7_000_000, 4_000_000)]
        );
        // Words are said on the cut's own clock.
        let words = WordColumns {
            text: vec!["yes".to_owned()],
            start_time: vec![250],
            end_time: vec![500],
            ..WordColumns::default()
        };
        let words = words_of_parts(&first, vec![(0, words)]);
        assert_eq!(
            (words.start_time, words.end_time),
            (vec![2_250], vec![2_500])
        );
    }

    #[test]
    fn a_cut_whose_sound_follows_it_is_heard_from_the_angle_shown() {
        let mut draft = draft(true);
        let MaterialDraft { draft: inside, .. } = &mut draft.materials.drafts[0];
        // Only a picture is shown, so the camera's row is one.
        let row = &mut inside.as_mut().unwrap().tracks[0];
        row.kind = TrackType::Video;
        draft.tracks[0].segments[1].angle = Some("a".to_owned());
        let heard = heard_sound(&draft, &"cut-1".into()).unwrap();
        assert_eq!(
            places(&heard.parts),
            [("/camera.wav", 4_000_000, 5_000_000, 2_000_000)]
        );
    }

    #[test]
    fn a_cut_at_another_speed_or_backwards_is_heard_where_it_plays() {
        let mut draft = draft(false);
        let cut = &mut draft.tracks[0].segments[0];
        // Twice as fast and backwards: the recorder is heard first, last
        // sound first, and the 2 s before it began come last.
        cut.target.duration = Micros(2_000_000);
        cut.speed = 2.0;
        cut.reverse = true;
        let heard = heard_sound(&draft, &"cut-0".into()).unwrap();
        assert_eq!(
            places(&heard.parts),
            [("/recorder.wav", 1_000_000, 1_000_000, 1_000_000)]
        );
        assert_eq!(heard.parts[0].range.duration, Micros(2_000_000));
        assert!(heard.parts[0].reverse);
    }

    #[test]
    fn cuts_heard_from_one_recorder_are_one_stretch_of_it() {
        let draft = draft(false);
        let parts = |ids: &[&str]| {
            let cuts = ids.iter().map(|id| heard_sound(&draft, &(*id).into()));
            cuts.flat_map(|cut| cut.unwrap().parts).collect::<Vec<_>>()
        };
        assert_eq!(
            places(&run_on(parts(&["cut-1", "cut-2", "cut-0"]))),
            [("/recorder.wav", 1_000_000, 3_000_000, 8_000_000)]
        );
        // A cut taken out leaves two.
        assert_eq!(run_on(parts(&["cut-0", "cut-2"])).len(), 2);
    }

    #[test]
    fn a_plain_clip_plays_its_own_file_and_other_clips_nothing() {
        let mut draft = draft(false);
        draft.materials.audios.push(MaterialAudio {
            id: "song".into(),
            path: "/song.wav".to_owned(),
            ..MaterialAudio::default()
        });
        let song = Segment::new("song", "song", TimeRange::new(20_000_000, 1_000_000));
        draft.tracks[0].segments.push(song);
        let heard = heard_sound(&draft, &"song".into()).unwrap();
        assert_eq!(heard.parts.as_slice(), std::slice::from_ref(&heard.clip));
        assert_eq!(heard.clip, heard_clip(&draft, &"song".into()).unwrap());
        // Before the recorder began there is nothing to hear.
        let cut = &mut draft.tracks[0].segments[0];
        cut.source_range = Some(TimeRange::new(0, 1_000_000));
        cut.target.duration = Micros(1_000_000);
        assert_eq!(
            heard_sound(&draft, &"cut-0".into()),
            Err(HeardMiss::NoSound)
        );
        // A compound clip that is no multi-camera clip is not heard.
        draft.materials.drafts[0].multicam = None;
        assert_eq!(
            heard_sound(&draft, &"cut-2".into()),
            Err(HeardMiss::NotHeard)
        );
    }
}
