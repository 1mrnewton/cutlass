//! The pictures of titles and captions a movie has passed are let go.

use cutlass_engine::ReaderFactory;
use cutlass_model::{
    Draft, MaterialDraft, MaterialText, Micros, Segment, SegmentId, TimeRange, WordColumns,
};
use cutlass_renderer_software::SoftwareDevice;

use super::{NestKey, OpenClips};
use crate::Fonts;
use crate::frame::{Snapshot, frame};

const FONT: &[u8] = include_bytes!("../../../font/fixtures/sample.ttf");
const SECOND: i64 = 1_000_000;
/// The titles or captions of a long movie.
const MANY: i64 = 300;
/// The most pictures a row of them may keep at once: the one on screen and
/// one each side of it.
const FEW: usize = 3;

struct OneFont;

impl Fonts for OneFont {
    fn face(&self, path: &str) -> Option<&[u8]> {
        (path == "sample.ttf").then_some(FONT)
    }
}

/// A movie of `count` texts on one row, one after another and a second
/// each: captions of two words, or still titles. Each differs from the
/// one before it.
fn row(count: i64, captions: bool) -> Draft {
    let mut draft = Draft::empty("texts");
    draft.canvas_config.width = 128;
    draft.canvas_config.height = 72;
    for place in 0..count {
        let (one, other) = if place % 2 == 0 {
            ("A", "AB")
        } else {
            ("B", "A")
        };
        let mut text = MaterialText::new(format!("words-{place}"));
        text.font_size = 24.0;
        text.font_path = "sample.ttf".to_owned();
        text.text_color = "#FFFFFF".to_owned();
        if captions {
            let mut words = WordColumns::default();
            for (word, start, end) in [(one, 0, 400), (other, 500, 1_000)] {
                words.text.push(word.to_owned());
                words.start_time.push(start);
                words.end_time.push(end);
            }
            text.words = words;
        } else {
            text.content = format!("{one}{other}");
        }
        draft.materials.texts.push(text);
        let mut segment = Segment::new(
            format!("text-{place}"),
            format!("words-{place}"),
            TimeRange::new(place * SECOND, SECOND),
        );
        segment.render_index = 1;
        draft.tracks[0].segments.push(segment);
    }
    draft
}

/// `inside` as one compound clip that plays all `seconds` of it.
fn compound(inside: Draft, seconds: i64) -> Draft {
    let mut draft = Draft::empty("outer");
    draft.canvas_config.width = 128;
    draft.canvas_config.height = 72;
    draft.materials.drafts.push(MaterialDraft {
        id: "nest".into(),
        draft: Some(Box::new(inside)),
        ..MaterialDraft::default()
    });
    let mut segment = Segment::new("compound", "nest", TimeRange::new(0, seconds * SECOND));
    segment.source_range = Some(TimeRange::new(0, seconds * SECOND));
    segment.render_index = 1;
    draft.tracks[0].segments.push(segment);
    draft
}

/// The frame of `draft` at `time` from `clips`, at one revision throughout.
fn drawn(draft: &Draft, time: i64, clips: &mut OpenClips) -> Vec<u8> {
    let mut device = SoftwareDevice::new();
    frame(
        &Snapshot::with_fonts(draft, &OneFont),
        Micros(time),
        &mut device,
        &ReaderFactory::new(),
        clips,
        1,
    )
    .expect("frame")
    .rgba
}

/// The same frame from clips that have drawn nothing before it.
fn fresh(draft: &Draft, time: i64) -> Vec<u8> {
    drawn(draft, time, &mut OpenClips::new())
}

fn ink(rgba: &[u8]) -> bool {
    rgba.chunks(4).any(|pixel| pixel[3] > 128)
}

/// The title and caption pictures `clips` and its compounds keep.
fn pictures(clips: &OpenClips) -> usize {
    let nests = clips.nests.values().chain(clips.kept_nests.values());
    clips.texts.len() + clips.captions.len() + nests.map(pictures).sum::<usize>()
}

/// Two frames a second from the start of a movie of [`MANY`] seconds to
/// its end.
fn forward() -> impl Iterator<Item = i64> {
    (0..MANY * 2).map(|frame| frame * SECOND / 2)
}

#[test]
fn an_export_of_many_captions_keeps_only_the_pictures_by_its_time() {
    let draft = row(MANY, true);
    let mut clips = OpenClips::new();
    let mut most = 0;
    // One revision from end to end, as an export draws it.
    for time in forward() {
        clips.forward_to(Micros(time));
        assert!(
            ink(&drawn(&draft, time, &mut clips)),
            "the caption at {time}"
        );
        most = most.max(clips.captions.len());
    }
    assert!(most <= FEW, "{most} caption pictures were kept at once");
}

#[test]
fn looking_through_many_captions_without_an_edit_keeps_few_pictures() {
    let draft = row(MANY, true);
    let mut clips = OpenClips::new();
    let mut most = 0;
    // Played to the end, then dragged back to the start a caption at a
    // time, then to and fro across the whole movie.
    let back = (0..MANY).rev().map(|place| place * SECOND + SECOND / 2);
    let across = (0..MANY).map(|step| (step * 37 % MANY) * SECOND + SECOND / 4);
    for time in forward().chain(back).chain(across) {
        assert!(
            ink(&drawn(&draft, time, &mut clips)),
            "the caption at {time}"
        );
        most = most.max(clips.captions.len());
    }
    assert!(most <= FEW, "{most} caption pictures were kept at once");
}

#[test]
fn a_movie_of_many_still_titles_keeps_only_the_pictures_by_its_time() {
    let draft = row(MANY, false);
    let mut clips = OpenClips::new();
    let mut most = 0;
    for time in forward() {
        clips.forward_to(Micros(time));
        assert!(ink(&drawn(&draft, time, &mut clips)), "the title at {time}");
        most = most.max(clips.texts.len());
    }
    assert!(most <= FEW, "{most} title pictures were kept at once");
}

#[test]
fn many_captions_inside_a_compound_clip_keep_few_pictures() {
    let draft = compound(row(MANY, true), MANY);
    let mut clips = OpenClips::new();
    let mut most = 0;
    for time in forward() {
        assert!(
            ink(&drawn(&draft, time, &mut clips)),
            "the caption at {time}"
        );
        most = most.max(pictures(&clips));
    }
    assert!(
        clips
            .nests
            .contains_key(&NestKey::Clip(SegmentId::new("compound")))
    );
    assert!(most <= FEW, "{most} caption pictures were kept at once");
}

#[test]
fn a_text_on_screen_keeps_its_picture_and_every_frame_is_the_one_drawn_afresh() {
    for captions in [true, false] {
        let draft = row(12, captions);
        let mut clips = OpenClips::new();
        let kept = |clips: &OpenClips, place: i64| {
            let id = SegmentId::new(format!("text-{place}"));
            let caption = clips.captions.get(&id).map(|kept| kept.2.clone());
            caption.or_else(|| clips.texts.get(&id).map(|kept| kept.2.clone()))
        };
        // Four frames a second: a text is drawn once, and its later frames
        // show that picture.
        for frame in 0..48 {
            let time = frame * SECOND / 4;
            let place = time / SECOND;
            let before = kept(&clips, place);
            assert_eq!(drawn(&draft, time, &mut clips), fresh(&draft, time));
            let after = kept(&clips, place).expect("the picture on screen is kept");
            if let Some(before) = before {
                assert!(after.shares(&before), "text {place} was drawn again");
            }
        }
        // A time long passed, one beside it, and the end again.
        for time in [0, SECOND / 2, SECOND, 11 * SECOND, 3 * SECOND + 1] {
            assert_eq!(drawn(&draft, time, &mut clips), fresh(&draft, time));
        }
        // Neighbours differ, so a picture left from another text would show.
        assert_ne!(fresh(&draft, 0), fresh(&draft, SECOND));
    }
}

#[test]
fn the_text_just_left_keeps_its_picture_for_a_drag_back_over_the_cut() {
    for captions in [true, false] {
        let draft = row(4, captions);
        let mut clips = OpenClips::new();
        let kept = |clips: &OpenClips, place: i64| {
            let id = SegmentId::new(format!("text-{place}"));
            let caption = clips.captions.get(&id).map(|kept| kept.2.clone());
            caption.or_else(|| clips.texts.get(&id).map(|kept| kept.2.clone()))
        };
        drawn(&draft, SECOND / 2, &mut clips);
        let first = kept(&clips, 0).expect("the first text's picture");
        // Over the cut to the second text, and back.
        drawn(&draft, SECOND + SECOND / 2, &mut clips);
        let second = kept(&clips, 1).expect("the second text's picture");
        drawn(&draft, SECOND / 2, &mut clips);
        assert!(kept(&clips, 0).is_some_and(|kept| kept.shares(&first)));
        assert!(kept(&clips, 1).is_some_and(|kept| kept.shares(&second)));
        assert_eq!(pictures(&clips), 2);
        // A second after the first text ended it is let go, and a time
        // that shows it again draws it as it was.
        drawn(&draft, 2 * SECOND, &mut clips);
        assert!(kept(&clips, 0).is_none());
        assert!(kept(&clips, 1).is_some_and(|kept| kept.shares(&second)));
        assert_eq!(drawn(&draft, SECOND / 2, &mut clips), fresh(&draft, 0));
        let again = kept(&clips, 0).expect("drawn again");
        assert!(!again.shares(&first));
        assert_eq!(again.rgba(), first.rgba());
    }
}

#[test]
fn a_clip_at_an_end_of_the_clock_or_gone_from_the_draft_is_weighed_without_wrapping() {
    let shown = row(3, true);
    let mut clips = OpenClips::new();
    // The pictures left by a frame of `draft` at `time`, which finds the
    // first text's picture kept.
    let mut left = |draft: &Draft, time: i64| {
        drawn(&shown, SECOND / 2, &mut clips);
        assert_eq!(pictures(&clips), 1);
        clips.texts(draft, Micros(time));
        pictures(&clips)
    };
    // Its clip ends past the last time there is: that end is not carried
    // round to the first, and a time before the clip lets its picture go.
    let mut late = shown.clone();
    late.tracks[0].segments[0].target = TimeRange::new(i64::MAX - 10, i64::MAX);
    assert_eq!(left(&late, i64::MAX), 0);
    assert_eq!(left(&late, 0), 0);
    // Its clip starts at the first time there is, and is on screen then.
    let mut early = shown.clone();
    early.tracks[0].segments[0].target = TimeRange::new(i64::MIN, 5);
    assert_eq!(left(&early, i64::MIN), 1);
    assert_eq!(left(&early, i64::MAX), 0);
    // The picture of a clip the draft no longer has goes too.
    let mut gone = shown.clone();
    gone.tracks[0].segments.remove(0);
    assert_eq!(left(&gone, SECOND / 2), 0);
}
