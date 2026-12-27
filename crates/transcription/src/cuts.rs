//! Captions for several cuts of a multi-camera clip, heard in one go.
//!
//! The sound kept under the cuts is one recording, so it is heard as one: a
//! word on a cut is heard whole, and thirty cuts are one job. Each caption
//! then belongs to the cut it is said in, so it moves, goes and is heard
//! again with it, as one made from that cut alone does.

use cutlass_model::{Draft, Micros, SegmentId, TimeRange, TrackId, WordColumns};
use cutlass_session::{HeardBy, Request};

use crate::angles::{HeardSound, heard_sound, run_on};
use crate::captions::{HeardClip, HeardMiss, caption_requests_on, caption_row};

/// What several cuts sound, one after another.
#[derive(Clone, Debug, PartialEq)]
pub struct HeardCuts {
    /// The cuts with something to hear, in time order.
    pub cuts: Vec<HeardClip>,
    /// The whole stretch from the first to the last, and what is heard in
    /// it, with what runs on from one cut into the next made one part.
    pub sound: HeardSound,
}

/// The sound of the cuts `ids`. One with nothing to hear is left out.
///
/// # Errors
///
/// As [`heard_sound`], when none of them has anything to hear.
pub fn heard_cuts(draft: &Draft, ids: &[SegmentId]) -> Result<HeardCuts, HeardMiss> {
    let mut miss = HeardMiss::NoSound;
    let mut cuts = Vec::with_capacity(ids.len());
    let mut parts = Vec::new();
    for id in ids {
        match heard_sound(draft, id) {
            Ok(sound) => {
                cuts.push(sound.clip);
                parts.extend(sound.parts);
            }
            Err(HeardMiss::NoSound) => {}
            Err(other) => miss = other,
        }
    }
    cuts.sort_by_key(|cut| cut.target.start);
    let first = cuts.first().ok_or(miss)?;
    let start = first.target.start;
    let end = cuts.iter().map(|cut| cut.target.end()).max();
    let long = end.map_or(0, |end| end.0 - start.0);
    let clip = HeardClip {
        source_id: first.source_id.clone(),
        path: String::new(),
        range: TimeRange::new(0, long),
        reverse: false,
        speed_holds: true,
        target: TimeRange::new(start.0, long),
    };
    Ok(HeardCuts {
        sound: HeardSound {
            clip,
            parts: run_on(parts),
        },
        cuts,
    })
}

/// `words`, on the clock of the whole stretch, shared out to the cut most of
/// each is said in, on that cut's own clock.
fn words_of_cuts(heard: &HeardCuts, words: &WordColumns) -> Vec<WordColumns> {
    let mut each: Vec<WordColumns> = heard
        .cuts
        .iter()
        .map(|_| WordColumns {
            rest: words.rest.clone(),
            ..WordColumns::default()
        })
        .collect();
    let from = heard.sound.clip.target.start.0;
    let times = words.start_time.iter().zip(&words.end_time);
    for ((start, end), text) in times.zip(&words.text) {
        let start = from.saturating_add(start.saturating_mul(1_000));
        let end = from.saturating_add(end.saturating_mul(1_000)).max(start);
        let middle = Micros(start + (end - start) / 2);
        // The cuts are in time order: the last that began by then.
        let at = heard.cuts.partition_point(|cut| cut.target.start <= middle);
        let at = at.saturating_sub(1);
        let (Some(cut), Some(mine)) = (heard.cuts.get(at), each.get_mut(at)) else {
            continue;
        };
        let on_cut = |time: i64| (time - cut.target.start.0).clamp(0, cut.target.duration.0);
        mine.start_time.push(on_cut(start) / 1_000);
        mine.end_time.push(on_cut(end) / 1_000);
        mine.text.push(text.clone());
    }
    each
}

/// The requests that caption the cuts with `words`, on the clock of
/// `heard.sound`: as [`crate::caption_requests`] for each cut, all on one
/// row. Applied together they are one undo step.
///
/// # Errors
///
/// [`HeardMiss::NothingHeard`] when there are no words.
pub fn cut_caption_requests(
    draft: &Draft,
    heard: &HeardCuts,
    words: &WordColumns,
    face: &str,
    by: &HeardBy,
    fresh: &mut dyn FnMut(&str) -> String,
) -> Result<Vec<Request>, HeardMiss> {
    let track_id = caption_row(draft, &heard.sound.clip.target)
        .unwrap_or_else(|| TrackId::new(fresh("captions")));
    let mut requests = Vec::new();
    for (cut, words) in heard.cuts.iter().zip(words_of_cuts(heard, words)) {
        if !words.text.is_empty() {
            requests.extend(caption_requests_on(
                &track_id, cut, &words, face, by, fresh,
            )?);
        }
    }
    if requests.is_empty() {
        return Err(HeardMiss::NothingHeard);
    }
    Ok(requests)
}

#[cfg(test)]
mod tests {
    use cutlass_session::Session;

    use super::*;
    use crate::angles::tests::draft;

    const S: i64 = 1_000_000;

    fn ids(ids: &[&str]) -> Vec<SegmentId> {
        ids.iter().map(|id| SegmentId::new(*id)).collect()
    }

    fn said(words: &[(&str, i64, i64)]) -> WordColumns {
        WordColumns {
            text: words.iter().map(|word| word.0.to_owned()).collect(),
            start_time: words.iter().map(|word| word.1).collect(),
            end_time: words.iter().map(|word| word.2).collect(),
            ..WordColumns::default()
        }
    }

    #[test]
    fn the_cuts_of_one_recorder_are_heard_as_one_stretch_whatever_their_order() {
        let draft = draft(false);
        let heard = heard_cuts(&draft, &ids(&["cut-2", "cut-0", "cut-1"])).unwrap();
        assert_eq!(heard.sound.parts.len(), 1);
        assert_eq!(heard.sound.parts[0].target, TimeRange::new(3 * S, 8 * S));
        assert_eq!(heard.sound.clip.target, TimeRange::new(S, 10 * S));
        let order: Vec<&str> = heard.cuts.iter().map(|c| c.source_id.as_str()).collect();
        assert_eq!(order, ["cut-0", "cut-1", "cut-2"]);
        // With one left out there are two stretches.
        let heard = heard_cuts(&draft, &ids(&["cut-2", "cut-0"])).unwrap();
        assert_eq!(heard.sound.parts.len(), 2);
    }

    #[test]
    fn a_cut_with_nothing_to_hear_is_left_out_and_none_at_all_is_a_miss() {
        let mut draft = draft(false);
        // The first cut ends before the recorder began.
        let cut = &mut draft.tracks[0].segments[0];
        cut.source_range = Some(TimeRange::new(0, S));
        cut.target.duration = Micros(S);
        let heard = heard_cuts(&draft, &ids(&["cut-0", "cut-1"])).unwrap();
        assert_eq!(heard.cuts.len(), 1);
        assert_eq!(
            heard_cuts(&draft, &ids(&["cut-0"])),
            Err(HeardMiss::NoSound)
        );
        assert_eq!(heard_cuts(&draft, &[]), Err(HeardMiss::NoSound));
    }

    #[test]
    fn captions_go_on_one_row_each_inside_the_cut_it_is_said_in() {
        let mut draft = draft(false);
        // The cuts start at 1 s, where a packed row would not leave them.
        draft.config.maintrack_adsorb = false;
        let heard = heard_cuts(&draft, &ids(&["cut-0", "cut-1", "cut-2"])).unwrap();
        // The cuts are at 5 s and 7 s; the clock starts at 1 s. "over" is
        // said across the first cut, most of it after.
        let words = said(&[
            ("before", 2_500, 3_000),
            ("over", 3_900, 4_400),
            ("after", 4_500, 5_000),
            ("last", 9_000, 9_900),
        ]);
        let mut n = 0;
        let mut fresh = |prefix: &str| {
            n += 1;
            format!("{prefix}-{n}")
        };
        let requests =
            cut_caption_requests(&draft, &heard, &words, "", &HeardBy::default(), &mut fresh)
                .unwrap();
        let mut session = Session::open(draft);
        session.apply(0, &requests).unwrap();
        let draft = session.draft();
        let rows: Vec<_> = draft.tracks.iter().filter(|row| !row.is_main()).collect();
        assert_eq!(rows.len(), 1, "one row for all of them");
        let owner = |id: &SegmentId| {
            let mut pairs = draft.relationships.iter().flat_map(|all| &all.id_to_id);
            pairs
                .find(|pair| pair.dependent == *id)
                .unwrap()
                .owner
                .to_string()
        };
        let captions: Vec<(String, i64, String)> = rows[0]
            .segments
            .iter()
            .map(|line| {
                let mut texts = draft.materials.texts.iter();
                let text = texts.find(|text| text.id == line.material_id).unwrap();
                (owner(&line.id), line.target.start.0, text.content.clone())
            })
            .collect();
        assert_eq!(
            captions,
            [
                ("cut-0".to_owned(), 3_500_000, "before".to_owned()),
                ("cut-1".to_owned(), 5 * S, "over after".to_owned()),
                ("cut-2".to_owned(), 10 * S, "last".to_owned()),
            ]
        );
        session.undo().unwrap();
        assert_eq!(session.draft().tracks.len(), 1, "one undo step");
    }

    #[test]
    fn no_words_make_no_captions() {
        let draft = draft(false);
        let heard = heard_cuts(&draft, &ids(&["cut-0", "cut-1"])).unwrap();
        let made = cut_caption_requests(
            &draft,
            &heard,
            &WordColumns::default(),
            "",
            &HeardBy::default(),
            &mut |prefix| prefix.to_owned(),
        );
        assert_eq!(made, Err(HeardMiss::NothingHeard));
    }
}
