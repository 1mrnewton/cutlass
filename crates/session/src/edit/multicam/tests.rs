use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use cutlass_model::{
    LinkPair, MaterialAudio, MaterialTransition, MaterialVideo, PlayedRows, TrackAttribute,
    VOLUME_KEY,
};
use cutlass_store::{Folder, RepairNote, open};

use super::*;
use crate::request::Request;
use crate::session::Session;

mod flatten;
mod roll;

const S: i64 = 1_000_000;

/// A project folder that goes when the test is done with it.
struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        Self(std::env::temp_dir().join(format!("cutlass-multicam-{}-{n}", std::process::id())))
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A session in which every request is also undone, redone, saved and
/// opened again.
struct Bench {
    session: Session,
}

impl Bench {
    fn new(draft: Draft) -> Self {
        Self {
            session: Session::open(draft),
        }
    }

    fn draft(&self) -> &Draft {
        self.session.draft()
    }

    /// Set the draft up, with none of the checks.
    fn given(&mut self, request: Request) {
        let revision = self.session.revision();
        self.session.apply(revision, &[request]).unwrap();
    }

    fn apply(&mut self, request: Request) {
        let before = self.draft().clone();
        self.given(request);
        let after = self.draft().clone();
        self.session.undo().unwrap();
        assert!(self.draft() == &before, "one undo puts the draft back");
        self.session.redo().unwrap();
        assert!(self.draft() == &after);
        let temp = Temp::new();
        Folder::new(after.clone()).save(&temp.0).unwrap();
        let opened = open(&temp.0).unwrap();
        // A short cut on a curve can be a microsecond off its footage.
        let odd = |note: &&RepairNote| !matches!(note, RepairNote::SpeedDuration { .. });
        assert_eq!(opened.report.iter().find(odd), None);
        assert_eq!(opened.folder.draft, after);
    }

    fn refuse(&mut self, request: Request, why: &EditError) {
        let before = self.draft().clone();
        let revision = self.session.revision();
        assert_eq!(self.session.apply(revision, &[request]).as_ref(), Err(why));
        assert!(self.draft() == &before, "a refusal changes nothing");
        assert_eq!(self.session.revision(), revision);
        assert!(!why.to_string().is_empty());
    }

    fn segment(&self, id: &str) -> &Segment {
        let (track, index) = locate(self.draft(), &id.into()).unwrap();
        &self.draft().tracks[track].segments[index]
    }

    fn cams(&self) -> &Multicam {
        self.draft().materials.drafts[0].multicam.as_ref().unwrap()
    }

    fn inside(&self) -> &Draft {
        self.draft().materials.drafts[0].draft.as_deref().unwrap()
    }

    /// The clips of a row by when they start and end, in seconds.
    #[allow(clippy::cast_precision_loss)]
    fn row(&self, id: &str) -> Vec<(String, f64, f64)> {
        spans(self.draft(), id)
    }

    fn inner(&self, id: &str) -> Vec<(String, f64, f64)> {
        spans(self.inside(), id)
    }

    /// Each cut on the main row: when it starts, where it plays the inside
    /// from, and its angle.
    #[allow(clippy::cast_precision_loss)]
    fn cuts(&self) -> Vec<(f64, f64, &str)> {
        self.draft().tracks[main_row(self.draft())]
            .segments
            .iter()
            .filter(|segment| segment.angle.is_some())
            .map(|segment| {
                (
                    segment.target.start.0 as f64 / 1e6,
                    segment.source_range.as_ref().unwrap().start.0 as f64 / 1e6,
                    segment.angle.as_deref().unwrap(),
                )
            })
            .collect()
    }

    fn muted(&self) -> Vec<(&str, bool)> {
        let rows = self.inside().tracks.iter();
        rows.map(|row| (row.name.as_str(), row.attribute.is_muted()))
            .collect()
    }
}

fn main_row(draft: &Draft) -> usize {
    draft.tracks.iter().position(Track::is_main).unwrap()
}

#[allow(clippy::cast_precision_loss)]
fn spans(draft: &Draft, id: &str) -> Vec<(String, f64, f64)> {
    let row = draft.tracks.iter().find(|row| row.id.as_str() == id);
    row.unwrap()
        .segments
        .iter()
        .map(|segment| {
            (
                segment.id.to_string(),
                segment.target.start.0 as f64 / 1e6,
                end(&segment.target) as f64 / 1e6,
            )
        })
        .collect()
}

fn span(id: &str, from: f64, to: f64) -> (String, f64, f64) {
    (id.to_owned(), from, to)
}

fn clip(id: &str, start: i64, length: i64) -> Segment {
    let mut segment = Segment::new(id, format!("m-{id}"), TimeRange::new(start, length));
    segment.source_range = Some(TimeRange::new(0, length));
    segment
}

/// The main row has cameras one (10 s) and two (8 s) and another shot (2 s),
/// an overlay has camera three (6 s), and there is a recorder (12 s).
fn footage(magnet: bool) -> Draft {
    let mut draft = Draft::empty("D");
    draft.config.maintrack_adsorb = magnet;
    draft.tracks[0].id = "main".into();
    for id in ["one", "two", "shot", "three"] {
        let mut video = MaterialVideo::new(format!("m-{id}"));
        video.kind = "video".to_owned();
        video.path = format!("/{id}.mp4");
        video.duration = Micros(60 * S);
        video.width = 1920;
        video.height = 1080;
        video.has_audio = true;
        draft.materials.videos.push(video);
    }
    draft.materials.audios.push(MaterialAudio {
        id: "m-tape".into(),
        path: "/tape.wav".to_owned(),
        duration: Micros(60 * S),
        ..MaterialAudio::default()
    });
    draft.tracks[0].segments = vec![
        clip("one", 0, 10 * S),
        clip("two", 10 * S, 8 * S),
        clip("shot", 18 * S, 2 * S),
    ];
    let mut over = Track::main("over");
    over.flag = TrackFlag::SubVideo;
    over.segments.push(clip("three", S, 6 * S));
    draft.tracks.insert(0, over);
    let mut tape = Track::main("sound");
    tape.kind = TrackType::Audio;
    tape.segments.push(clip("tape", 0, 12 * S));
    draft.tracks.push(tape);
    draft.duration = Micros(20 * S);
    draft
}

fn angle(id: &str, clips: &[(&str, i64)]) -> NewAngle {
    NewAngle {
        id: id.to_owned(),
        clips: clips
            .iter()
            .map(|(clip, start)| AngleClip {
                segment_id: (*clip).into(),
                start: Micros(*start),
            })
            .collect(),
        ..NewAngle::default()
    }
}

fn create(angles: Vec<NewAngle>) -> Request {
    Request::CreateMulticam {
        segment_id: "cam".into(),
        material_id: "cams".into(),
        angles,
        angle: None,
        sound: None,
        follow: false,
    }
}

/// Camera two started 2 s after camera one, and the recorder 1 s before it.
fn all() -> Vec<NewAngle> {
    vec![
        angle("a", &[("one", 0)]),
        angle("b", &[("two", 2 * S)]),
        angle("c", &[("three", 3 * S)]),
        angle("t", &[("tape", -S)]),
    ]
}

/// The multi-camera clip of [`all`], 12 s from 0, with the shot after it.
fn filmed() -> Bench {
    let mut bench = Bench::new(footage(true));
    bench.given(create(all()));
    bench
}

fn cut(at: i64, angle: &str) -> AngleCut {
    AngleCut {
        at: Micros(at),
        angle: angle.to_owned(),
        segment_id: SegmentId::default(),
    }
}

fn cut_list(id: &str, cuts: Vec<AngleCut>, replace: bool) -> Request {
    Request::CutAngles {
        segment_id: id.into(),
        cuts,
        replace,
    }
}

fn switch(id: &str, at: i64, angle: &str, right: &str) -> Request {
    Request::SwitchAngle {
        segment_id: id.into(),
        at: Micros(at),
        angle: angle.to_owned(),
        right_id: right.into(),
    }
}

fn set(id: &str, angle: &str) -> Request {
    Request::SetAngle {
        segment_id: id.into(),
        angle: angle.to_owned(),
    }
}

fn sound(angle: Option<&str>, follow: bool) -> Request {
    Request::SetMulticamSound {
        segment_id: "cam".into(),
        angle: angle.map(str::to_owned),
        follow,
    }
}

fn slide(angle: &str, by: i64) -> Request {
    Request::SlideAngle {
        segment_id: "cam".into(),
        angle: angle.to_owned(),
        by: Micros(by),
    }
}

fn rename(angle: &str, name: &str) -> Request {
    Request::RenameAngle {
        segment_id: "cam".into(),
        angle: angle.to_owned(),
        name: name.to_owned(),
    }
}

fn lock(row: &str) -> Request {
    Request::SetTrackAttribute {
        track_id: row.into(),
        bit: TrackAttribute::LOCK,
        on: true,
    }
}

fn no_angle(id: &str) -> EditError {
    MulticamError::NoAngle {
        id: id.to_owned(),
        angles: "\"a\", \"b\", \"c\", \"t\"".to_owned(),
    }
    .into()
}

/// What each clip on the main row plays of each angle at moments through
/// it: the footage time, by angle.
fn played(bench: &Bench, angle: &str) -> Vec<Option<i64>> {
    let track = &bench.cams().angle(angle).unwrap().track;
    let row = bench.inside().tracks.iter().find(|row| &row.id == track);
    let row = row.unwrap();
    let mut all = Vec::new();
    for cut in &bench.draft().tracks[main_row(bench.draft())].segments {
        if cut.angle.is_none() {
            continue;
        }
        let source = cut.source_range.as_ref().unwrap();
        for step in 0..8 {
            let at = source.start.0 + source.duration.0 * step / 8;
            all.push(
                row.segments
                    .iter()
                    .find(|clip| clip.target.start.0 <= at && at < end(&clip.target))
                    .map(|clip| {
                        at - clip.target.start.0 + clip.source_range.as_ref().unwrap().start.0
                    }),
            );
        }
    }
    all
}

#[test]
fn clips_on_several_rows_become_one_clip_with_the_earliest_start_at_0() {
    for magnet in [true, false] {
        let mut bench = Bench::new(footage(magnet));
        bench.apply(create(all()));
        let clip = bench.segment("cam");
        assert_eq!(clip.target, TimeRange::new(0, 12 * S));
        assert_eq!(clip.source_range, Some(TimeRange::new(0, 12 * S)));
        // Camera one plays longest, so it shows; the recorder is heard.
        assert_eq!(clip.angle.as_deref(), Some("a"));
        assert_eq!(bench.cams().sound.as_deref(), Some("t"));
        assert!(!bench.cams().follow);
        assert_eq!(bench.inner("cams-a"), [span("one", 1.0, 11.0)]);
        assert_eq!(bench.inner("cams-b"), [span("two", 3.0, 11.0)]);
        assert_eq!(bench.inner("cams-c"), [span("three", 4.0, 10.0)]);
        assert_eq!(bench.inner("cams-t"), [span("tape", 0.0, 12.0)]);
        assert_eq!(
            bench.muted(),
            [
                ("Camera 1", true),
                ("Camera 2", true),
                ("Camera 3", true),
                ("Sound 4", false)
            ]
        );
        let rows = &bench.inside().tracks;
        assert!(rows[2].is_main() && !rows[0].is_main());
        assert_eq!(bench.inside().duration, Micros(12 * S));
        let angle = &bench.cams().angles[1];
        assert_eq!((angle.name.as_str(), &*angle.sync), ("Camera 2", "hand"));
        // The rows the clips left are gone, and the footage went inside.
        assert_eq!(bench.draft().tracks.len(), 1);
        assert_eq!(bench.inside().materials.videos.len(), 3);
        let shot = if magnet { 12.0 } else { 18.0 };
        assert_eq!(
            bench.row("main"),
            [span("cam", 0.0, 12.0), span("shot", shot, shot + 2.0)]
        );
    }
}

#[test]
fn clips_on_one_row_leave_the_rest_of_the_row() {
    let angles = || vec![angle("b", &[("two", 0)]), angle("s", &[("shot", 7 * S)])];
    let mut bench = Bench::new(footage(true));
    bench.apply(create(angles()));
    // It starts where the first of them did, and covers both.
    assert_eq!(
        bench.row("main"),
        [span("one", 0.0, 10.0), span("cam", 10.0, 19.0)]
    );
    assert_eq!(bench.inner("cams-s"), [span("shot", 7.0, 9.0)]);
    // With no recorder the first camera is heard.
    assert_eq!(bench.cams().sound.as_deref(), Some("b"));
    let mut bench = Bench::new(footage(false));
    bench.apply(create(angles()));
    assert_eq!(bench.segment("cam").target, TimeRange::new(10 * S, 9 * S));
}

#[test]
fn a_row_with_no_magnet_must_have_room() {
    let angles = || vec![angle("a", &[("one", 0)]), angle("c", &[("three", 9 * S)])];
    // 15 s from 0 would run over camera two, at 10 s.
    let mut bench = Bench::new(footage(false));
    let before = bench.draft().clone();
    let revision = bench.session.revision();
    let refused = bench.session.apply(revision, &[create(angles())]);
    assert!(matches!(refused, Err(EditError::Overlap { .. })));
    assert_eq!(bench.draft(), &before);
    // The magnet moves it along.
    let mut bench = Bench::new(footage(true));
    bench.apply(create(angles()));
    assert_eq!(
        bench.row("main"),
        [
            span("cam", 0.0, 15.0),
            span("two", 15.0, 23.0),
            span("shot", 23.0, 25.0)
        ]
    );
}

#[test]
fn clips_off_the_main_row_stay_off_it() {
    let mut bench = Bench::new(footage(true));
    bench.apply(create(vec![
        angle("c", &[("three", 0)]),
        angle("t", &[("tape", 500_000)]),
    ]));
    assert_eq!(bench.row("over"), [span("cam", 1.0, 13.5)]);
    assert_eq!(bench.row("main").len(), 3);
}

#[test]
fn an_angle_can_have_two_clips_and_what_was_asked_for() {
    let mut two = angle("b", &[("two", 0), ("shot", 9 * S)]);
    two.name = format!("  Wide \n {}", "x".repeat(200));
    two.sync = "sound".to_owned();
    two.confidence = Some(0.75);
    two.drift_ppm = Some(-3.5);
    let mut bench = Bench::new(footage(true));
    bench.apply(Request::CreateMulticam {
        segment_id: "cam".into(),
        material_id: "cams".into(),
        angles: vec![angle("a", &[("one", 0)]), two],
        angle: Some("b".to_owned()),
        sound: Some("a".to_owned()),
        follow: true,
    });
    assert_eq!(
        bench.inner("cams-b"),
        [span("two", 0.0, 8.0), span("shot", 9.0, 11.0)]
    );
    assert_eq!(bench.segment("cam").angle.as_deref(), Some("b"));
    let cams = bench.cams();
    assert!(cams.follow);
    assert_eq!(cams.sound.as_deref(), Some("a"));
    let angle = &cams.angles[1];
    assert_eq!(angle.name.chars().count(), MAX_ANGLE_NAME);
    assert!(angle.name.starts_with("Wide xxx"));
    assert_eq!(
        (angle.sync.as_str(), angle.confidence),
        ("sound", Some(0.75))
    );
    assert_eq!(angle.drift_ppm, Some(-3.5));

    // Two clips of one angle cannot play at once.
    let mut bench = Bench::new(footage(true));
    let before = bench.draft().clone();
    let over = create(vec![
        angle_of("a", "one"),
        self::angle("b", &[("two", 0), ("shot", 7 * S)]),
    ]);
    assert!(matches!(
        bench.session.apply(0, &[over]),
        Err(EditError::Overlap { .. })
    ));
    assert_eq!(bench.draft(), &before);
}

fn angle_of(id: &str, clip: &str) -> NewAngle {
    angle(id, &[(clip, 0)])
}

#[test]
fn the_surest_camera_is_heard_when_there_is_no_recorder() {
    let sure = |id: &str, clip: &str, confidence| NewAngle {
        confidence: Some(confidence),
        ..angle_of(id, clip)
    };
    let mut bench = Bench::new(footage(true));
    bench.apply(create(vec![
        sure("a", "one", 0.4),
        sure("b", "two", 0.9),
        sure("c", "three", 0.6),
    ]));
    assert_eq!(bench.cams().sound.as_deref(), Some("b"));
    // A movie with no sound is not picked over one with some.
    let mut draft = footage(true);
    draft.materials.videos[1].has_audio = false;
    let mut bench = Bench::new(draft);
    bench.apply(create(vec![
        sure("a", "one", 0.4),
        sure("b", "two", 0.9),
        sure("c", "three", 0.6),
    ]));
    assert_eq!(bench.cams().sound.as_deref(), Some("c"));
    // One whose sound went elsewhere cannot be heard at all.
    let mut draft = footage(true);
    draft.materials.videos[1].has_sound_separated = true;
    let mut bench = Bench::new(draft);
    bench.apply(create(all()));
    bench.refuse(
        sound(Some("b"), false),
        &MulticamError::Silent {
            angle: "b".to_owned(),
        }
        .into(),
    );
}

#[test]
fn a_camera_whose_file_has_no_sound_cannot_be_the_one_heard() {
    let silent = |ids: &[usize]| {
        let mut draft = footage(true);
        for id in ids {
            draft.materials.videos[*id].note_sound(false);
        }
        Bench::new(draft)
    };
    let refusal = MulticamError::Silent {
        angle: "b".to_owned(),
    };
    let mut bench = silent(&[1]);
    let mut asked = create(all());
    if let Request::CreateMulticam { sound, .. } = &mut asked {
        *sound = Some("b".to_owned());
    }
    bench.refuse(asked, &refusal.clone().into());
    bench.apply(create(all()));
    assert!(!bench.cams().has_sound(bench.inside(), "b"));
    bench.refuse(sound(Some("b"), false), &refusal.into());
    // With no sound in any of them, none is chosen.
    let mut bench = silent(&[0, 1, 3]);
    bench.apply(create(all()[..3].to_vec()));
    assert_eq!(bench.cams().sound, None);
    // The file of another take may have some.
    let mut bench = silent(&[1]);
    bench.apply(Request::LinkMedia {
        material_id: "m-two".into(),
        path: "/two-again.mp4".to_owned(),
        width: 1920,
        height: 1080,
        duration: Micros(60 * S),
    });
    bench.apply(create(all()));
    bench.apply(sound(Some("b"), false));
}

#[test]
fn a_camera_takes_its_extracted_sound_in_with_it() {
    let extracted = || {
        let mut bench = Bench::new(footage(true));
        bench.given(Request::ExtractAudio {
            source_id: "one".into(),
            track_id: "own".into(),
            segment_id: "one-sound".into(),
            material_id: "m-one-sound".into(),
        });
        bench.given(Request::SetVolume {
            segment_id: "one-sound".into(),
            volume: 0.5,
        });
        bench
    };
    let mut bench = extracted();
    bench.apply(create(all()));
    let one = &bench.inside().tracks[0].segments[0];
    assert_eq!((one.id.as_str(), one.volume), ("one", 0.5));
    assert!(bench.cams().has_sound(bench.inside(), "a"));
    assert!(locate(bench.draft(), &"one-sound".into()).is_err());
    assert!(
        bench
            .draft()
            .tracks
            .iter()
            .all(|row| row.id.as_str() != "own")
    );

    // Cut away from its picture, it is not taken without a word.
    let mut bench = extracted();
    bench.given(Request::Split {
        segment_id: "one-sound".into(),
        at: Micros(4 * S),
        right_id: "rest".into(),
    });
    bench.refuse(
        create(all()),
        &MulticamError::SoundApart {
            clip: "one".into(),
            sound: "one-sound".into(),
        }
        .into(),
    );
    // On an angle of its own it stays a sound.
    let mut bench = extracted();
    let mut angles = all();
    angles.push(angle_of("own", "one-sound"));
    bench.apply(create(angles));
    assert!(bench.cams().has_sound(bench.inside(), "own"));
    assert!(!bench.cams().has_picture(bench.inside(), "own"));
}

/// [`footage`] with camera one's sound extracted to `one-sound` on the row
/// `own`, then `edits`.
fn extracted_with(edits: Vec<Request>) -> Bench {
    let mut bench = Bench::new(footage(true));
    bench.given(Request::ExtractAudio {
        source_id: "one".into(),
        track_id: "own".into(),
        segment_id: "one-sound".into(),
        material_id: "m-one-sound".into(),
    });
    for edit in edits {
        bench.given(edit);
    }
    bench
}

fn volume_group(points: &[(i64, f64)]) -> CommonKeyframeGroup {
    CommonKeyframeGroup {
        property_type: VOLUME_KEY.to_owned(),
        keyframe_list: points
            .iter()
            .map(|(at, volume)| CommonKeyframe {
                curve_type: "Line".to_owned(),
                time_offset: Micros(*at),
                values: vec![*volume],
                ..CommonKeyframe::default()
            })
            .collect(),
        ..CommonKeyframeGroup::default()
    }
}

fn volume_points(segment: &Segment) -> Vec<(i64, f64)> {
    volume_keys(segment)
        .iter()
        .flat_map(|group| &group.keyframe_list)
        .map(|key| (key.time_offset.0, key.values[0]))
        .collect()
}

fn fade(clip: &str, fade_in: i64, fade_out: i64) -> Request {
    Request::SetFade {
        segment_id: clip.into(),
        fade_id: format!("{clip}-ramp").as_str().into(),
        fade_in: Micros(fade_in),
        fade_out: Micros(fade_out),
    }
}

#[test]
fn a_camera_keeps_what_was_done_to_its_extracted_sound() {
    let sound = || SegmentId::new("one-sound");
    let words = cutlass_model::WordColumns {
        text: vec!["hello".to_owned()],
        start_time: vec![0],
        end_time: vec![900],
        ..Default::default()
    };
    let mut bench = extracted_with(vec![
        // The picture's own volume keys are not what was heard.
        Request::SetKeyframes {
            segment_id: "one".into(),
            keyframes: vec![volume_group(&[(0, 3.0)])],
        },
        Request::SetVoice {
            segment_id: sound(),
            voice: Some(cutlass_model::VoiceChange {
                id: "radio".to_owned(),
                amount: 0.8,
                rest: serde_json::Map::new(),
            }),
        },
        Request::SetCleanVoice {
            segment_id: sound(),
            reduce_noise: true,
            enhance: Some(75.0),
        },
        Request::SetFillChannel {
            segment_id: sound(),
            side: Some(cutlass_model::FillChannel::Left),
        },
        Request::SetKeyframes {
            segment_id: sound(),
            keyframes: vec![volume_group(&[(0, 0.0), (S, 1.0)])],
        },
        Request::AddCaption {
            source_id: sound(),
            track_id: "words".into(),
            segment_id: "hello".into(),
            material_id: "m-hello".into(),
            words,
            span: None,
            face: String::new(),
            heard: None,
        },
    ]);
    let was = bench.segment("one-sound").clone();
    assert!(was.voice.is_some() && was.clean_voice.is_some());
    bench.apply(create(all()));
    let one = &bench.inside().tracks[0].segments[0];
    assert_eq!(one.id.as_str(), "one");
    assert_eq!(one.voice, was.voice);
    assert_eq!(one.clean_voice, was.clean_voice);
    assert_eq!(one.fill_channel, was.fill_channel);
    assert_eq!(volume_points(one), [(0, 0.0), (S, 1.0)]);
    // What was captioned from the sound is still on the timeline.
    assert_eq!(bench.segment("hello").target.start, Micros(0));
}

#[test]
fn a_fade_of_an_extracted_sound_does_not_fade_the_picture() {
    let mut bench = extracted_with(vec![
        Request::SetVolume {
            segment_id: "one-sound".into(),
            volume: 0.8,
        },
        fade("one-sound", S / 2, S),
    ]);
    bench.apply(create(all()));
    let one = &bench.inside().tracks[0].segments[0];
    assert!(fade_of(bench.inside(), one).is_none());
    assert_eq!(
        volume_points(one),
        [(0, 0.0), (S / 2, 0.8), (9 * S, 0.8), (10 * S, 0.0)]
    );

    // Ramps that meet share the key between them.
    let mut bench = extracted_with(vec![fade("one-sound", 4 * S, 6 * S)]);
    bench.apply(create(all()));
    let one = &bench.inside().tracks[0].segments[0];
    assert_eq!(volume_points(one), [(0, 0.0), (4 * S, 1.0), (10 * S, 0.0)]);

    // One both have stays a fade.
    let mut bench = Bench::new(footage(true));
    bench.given(fade("one", S, S));
    bench.given(Request::ExtractAudio {
        source_id: "one".into(),
        track_id: "own".into(),
        segment_id: "one-sound".into(),
        material_id: "m-one-sound".into(),
    });
    bench.apply(create(all()));
    let one = &bench.inside().tracks[0].segments[0];
    assert!(fade_of(bench.inside(), one).is_some());
    assert!(volume_points(one).is_empty());

    // What keys cannot say is refused, and the sound can have an angle.
    let keyed = Request::SetKeyframes {
        segment_id: "one-sound".into(),
        keyframes: vec![volume_group(&[(0, 0.0), (S, 1.0)])],
    };
    for edits in [
        vec![keyed, fade("one-sound", S, 0)],
        vec![fade("one-sound", 6 * S, 6 * S)],
        vec![fade("one", S, 0), fade("one-sound", 2 * S, 0)],
        vec![fade("one", S, 0)],
    ] {
        let mut bench = extracted_with(edits);
        bench.refuse(
            create(all()),
            &MulticamError::SoundFaded {
                clip: "one".into(),
                sound: "one-sound".into(),
            }
            .into(),
        );
        let mut angles = all();
        angles.push(angle_of("own", "one-sound"));
        bench.apply(create(angles));
    }
}

#[test]
fn a_sound_that_was_silenced_stays_silent_and_is_not_the_one_chosen() {
    let mute = Request::SetTrackAttribute {
        track_id: "own".into(),
        bit: 1,
        on: true,
    };
    let keyed = Request::SetKeyframes {
        segment_id: "one-sound".into(),
        keyframes: vec![volume_group(&[(0, 0.5)])],
    };
    let mut bench = extracted_with(vec![keyed, fade("one-sound", S, 0), mute]);
    // Without the recorder, the first camera would be the one heard.
    let cameras: Vec<NewAngle> = all().into_iter().filter(|a| a.id != "t").collect();
    assert_eq!(cameras.len(), 3);
    bench.apply(create(cameras));
    let one = &bench.inside().tracks[0].segments[0];
    assert_eq!((one.volume, one.last_nonzero_volume), (0.0, 1.0));
    assert!(volume_points(one).is_empty());
    assert_eq!(bench.cams().sound.as_deref(), Some("b"));
}

#[test]
fn an_extracted_sound_turned_around_is_not_taken_back_as_it_was() {
    let mut bench = extracted_with(Vec::new());
    let mut draft = bench.draft().clone();
    let (track, index) = locate(&draft, &"one-sound".into()).unwrap();
    draft.tracks[track].segments[index].reverse = true;
    bench = Bench::new(draft);
    bench.refuse(
        create(all()),
        &MulticamError::SoundApart {
            clip: "one".into(),
            sound: "one-sound".into(),
        }
        .into(),
    );
}

#[test]
fn an_effect_bound_to_a_camera_goes_in_and_follows_it() {
    let mut bench = Bench::new(footage(true));
    for (id, on, start, length) in [
        ("shake", "two", 11 * S, 2 * S),
        ("blur", "one", 2 * S, 3 * S),
        // It hangs past the end of all the angles.
        ("late", "three", 6 * S, 5 * S),
    ] {
        bench.given(Request::AddEffect {
            track_id: format!("fx-{id}").as_str().into(),
            segment_id: id.into(),
            material_id: format!("m-{id}").as_str().into(),
            start: Micros(start),
            duration: Micros(length),
            effect_id: "recipe/shake".to_owned(),
        });
        bench.given(Request::BindEffect {
            segment_id: id.into(),
            clip: Some(on.into()),
        });
    }
    bench.apply(create(all()));
    // Camera two went from 10 s to 3 s, camera one from 0 to 1 s.
    let find = |id: &str| {
        let rows = bench.inside().tracks.iter();
        let segment = rows
            .flat_map(|row| &row.segments)
            .find(|s| s.id.as_str() == id);
        segment.unwrap().clone()
    };
    assert_eq!(find("shake").target, TimeRange::new(4 * S, 2 * S));
    assert_eq!(find("shake").bound_clip(), Some("two".into()));
    assert_eq!(find("blur").target, TimeRange::new(3 * S, 3 * S));
    assert_eq!(find("late").target, TimeRange::new(9 * S, 3 * S));
    assert!(locate(bench.draft(), &"shake".into()).is_err());
    // Sliding the camera takes its effect along.
    bench.apply(slide("b", S));
    let rows = bench.inside().tracks.iter();
    let shake = rows
        .flat_map(|row| &row.segments)
        .find(|segment| segment.id.as_str() == "shake");
    assert_eq!(shake.unwrap().target, TimeRange::new(5 * S, 2 * S));
}

#[test]
fn what_cannot_be_angles_is_refused() {
    let mut bench = Bench::new(footage(true));
    let one = || angle_of("a", "one");
    let two = || angle_of("b", "two");
    let refuse = |bench: &mut Bench, angles: Vec<NewAngle>, why: MulticamError| {
        bench.refuse(create(angles), &why.into());
    };
    refuse(&mut bench, vec![], MulticamError::AngleCount { given: 0 });
    refuse(
        &mut bench,
        vec![one()],
        MulticamError::AngleCount { given: 1 },
    );
    refuse(
        &mut bench,
        (0..65).map(|n| angle_of(&n.to_string(), "one")).collect(),
        MulticamError::AngleCount { given: 65 },
    );
    refuse(
        &mut bench,
        vec![one(), angle_of("a", "two")],
        MulticamError::AngleId { id: "a".into() },
    );
    refuse(
        &mut bench,
        vec![one(), angle_of(" ", "two")],
        MulticamError::AngleId { id: " ".into() },
    );
    refuse(
        &mut bench,
        vec![one(), angle("b", &[])],
        MulticamError::NoClips { angle: "b".into() },
    );
    refuse(
        &mut bench,
        vec![one(), angle_of("b", "one")],
        MulticamError::ClipTwice { clip: "one".into() },
    );
    refuse(
        &mut bench,
        vec![one(), angle("b", &[("two", 0), ("tape", 9 * S)])],
        MulticamError::MixedAngle { angle: "b".into() },
    );
    for odd in [
        NewAngle {
            sync: "guess".to_owned(),
            ..two()
        },
        NewAngle {
            confidence: Some(1.5),
            ..two()
        },
        NewAngle {
            drift_ppm: Some(f64::NAN),
            ..two()
        },
    ] {
        refuse(
            &mut bench,
            vec![one(), odd],
            MulticamError::AngleSync { angle: "b".into() },
        );
    }
    let missing = EditError::MissingSegment;
    bench.refuse(create(vec![one(), angle_of("b", "gone")]), &missing);
    let named = |angle: Option<&str>, sound: Option<&str>| Request::CreateMulticam {
        segment_id: "cam".into(),
        material_id: "cams".into(),
        angles: all(),
        angle: angle.map(str::to_owned),
        sound: sound.map(str::to_owned),
        follow: false,
    };
    bench.refuse(named(Some("z"), None), &no_angle("z"));
    bench.refuse(named(None, Some("z")), &no_angle("z"));
    let only = MulticamError::SoundOnly { angle: "t".into() };
    bench.refuse(named(Some("t"), None), &only.into());
    let ids = |segment: &str, material: &str| Request::CreateMulticam {
        segment_id: segment.into(),
        material_id: material.into(),
        angles: all(),
        angle: None,
        sound: None,
        follow: false,
    };
    bench.refuse(ids("shot", "cams"), &EditError::duplicate_segment("shot"));
    bench.refuse(ids("cam", "m-one"), &EditError::duplicate_material("m-one"));
    let far = angle("b", &[("two", i64::MIN)]);
    bench.refuse(create(vec![one(), far]), &EditError::TooLong);
    bench.given(lock("over"));
    bench.refuse(create(all()), &EditError::LockedTrack);
}

#[test]
fn sounds_alone_titles_and_changed_speeds_are_refused() {
    let mut draft = footage(true);
    draft.tracks[2].segments.push(clip("tape-2", 13 * S, S));
    draft.tracks[2].segments[1].material_id = "m-tape".into();
    let mut titles = Track::main("titles");
    titles.kind = TrackType::Text;
    titles.segments.push(clip("title", 0, S));
    draft.tracks.insert(0, titles);
    let mut bench = Bench::new(draft);
    bench.refuse(
        create(vec![angle_of("a", "tape"), angle_of("b", "tape-2")]),
        &MulticamError::NoPicture.into(),
    );
    bench.refuse(
        create(vec![angle_of("a", "one"), angle_of("b", "title")]),
        &MulticamError::NotFootage {
            clip: "title".into(),
        }
        .into(),
    );
    for change in [
        Request::SetConstantSpeed {
            segment_id: "two".into(),
            speed: 2.0,
        },
        curve("two"),
        Request::SetReverse {
            segment_id: "two".into(),
            reverse: true,
            path: String::new(),
        },
    ] {
        let mut bench = Bench::new(footage(true));
        bench.given(change);
        bench.refuse(
            create(all()),
            &MulticamError::ClipSpeed { clip: "two".into() }.into(),
        );
    }
}

fn curve(id: &str) -> Request {
    let point = |x, y| SpeedPoint {
        x,
        y,
        rest: serde_json::Map::new(),
    };
    Request::SetCurveSpeed {
        segment_id: id.into(),
        speed_id: "ramp".into(),
        points: vec![point(0.0, 0.5), point(0.5, 2.0), point(1.0, 1.0)],
        ease: false,
    }
}

#[test]
fn an_angle_is_shown_by_its_id() {
    let mut bench = filmed();
    bench.apply(set("cam", "b"));
    assert_eq!(bench.segment("cam").angle.as_deref(), Some("b"));
    bench.refuse(set("cam", "z"), &no_angle("z"));
    let only = MulticamError::SoundOnly { angle: "t".into() };
    assert!(only.to_string().contains("set_multicam_sound"));
    bench.refuse(set("cam", "t"), &only.into());
    let plain = MulticamError::NotMulticam {
        clip: "shot".into(),
    };
    bench.refuse(set("shot", "a"), &plain.into());
    bench.refuse(set("gone", "a"), &EditError::MissingSegment);
    bench.given(lock("main"));
    for request in [
        set("cam", "a"),
        switch("cam", S, "a", ""),
        cut_list("cam", vec![cut(S, "a")], true),
        sound(Some("a"), false),
        slide("a", S),
        rename("a", "Wide"),
    ] {
        bench.refuse(request, &EditError::LockedTrack);
    }
}

#[test]
fn switching_cuts_the_clip_and_shows_the_angle_from_there() {
    let mut bench = filmed();
    bench.apply(switch("cam", 5 * S, "b", "right"));
    assert_eq!(
        bench.row("main"),
        [
            span("cam", 0.0, 5.0),
            span("right", 5.0, 12.0),
            span("shot", 12.0, 14.0)
        ]
    );
    assert_eq!(bench.cuts(), [(0.0, 0.0, "a"), (5.0, 5.0, "b")]);
    // Both cuts play the one material.
    assert_eq!(bench.draft().materials.drafts.len(), 1);
    // At its first moment there is nothing to cut.
    bench.apply(switch("right", 5 * S, "c", "unused"));
    assert_eq!(bench.cuts(), [(0.0, 0.0, "a"), (5.0, 5.0, "c")]);
    // With no id one is made up.
    bench.apply(switch("right", 6 * S, "a", ""));
    assert_eq!(bench.segment("right-cut-1").target.start, Micros(6 * S));
    let time = |at: i64| {
        EditError::from(MulticamError::CutTime {
            at: Micros(at),
            from: Micros(0),
            to: Micros(5 * S),
        })
    };
    bench.refuse(switch("cam", 5 * S, "b", "x"), &time(5 * S));
    bench.refuse(switch("cam", -1, "b", "x"), &time(-1));
    let taken = EditError::duplicate_segment("right");
    bench.refuse(switch("cam", S, "b", "right"), &taken);
    bench.refuse(switch("cam", S, "z", "x"), &no_angle("z"));
}

#[test]
fn a_cut_inside_a_transition_is_refused() {
    let mut bench = filmed();
    let transition = MaterialTransition {
        id: "cross".into(),
        duration: Micros(S),
        is_overlap: true,
        ..MaterialTransition::default()
    };
    bench.given(Request::SetTransition {
        segment_id: "cam".into(),
        transition: Box::new(transition),
    });
    let at = 12 * S - 200_000;
    let why = MulticamError::CutTransition { at: Micros(at) };
    bench.refuse(switch("cam", at, "b", ""), &why.clone().into());
    bench.refuse(
        cut_list("cam", vec![cut(S, "b"), cut(at, "c")], true),
        &why.into(),
    );
    // Cut before it, the last piece keeps it, and joining gives it back.
    bench.apply(cut_list("cam", vec![cut(S, "b"), cut(4 * S, "c")], false));
    assert!(on_last(&bench, "cam-cut-2"));
    bench.apply(cut_list("cam", vec![cut(6 * S, "b")], true));
    assert!(on_last(&bench, "cam-cut-1"));
    assert_eq!(bench.draft().materials.transitions.len(), 1);
}

fn on_last(bench: &Bench, id: &str) -> bool {
    let row = &bench.draft().tracks[main_row(bench.draft())];
    let with = row
        .segments
        .iter()
        .filter(|segment| segment.extra_material_refs.contains(&"cross".into()));
    with.map(|segment| segment.id.as_str()).eq([id])
}

#[test]
fn a_cut_list_out_of_order_empty_or_too_long_is_refused() {
    let mut bench = filmed();
    bench.refuse(
        cut_list("cam", vec![], true),
        &MulticamError::CutCount { given: 0 }.into(),
    );
    let many = (0..=MAX_ANGLE_CUTS).map(|n| cut(i64::try_from(n).unwrap() * 1000, "a"));
    bench.refuse(
        cut_list("cam", many.collect(), false),
        &MulticamError::CutCount { given: 5001 }.into(),
    );
    for second in [S, 2 * S] {
        bench.refuse(
            cut_list("cam", vec![cut(2 * S, "a"), cut(second, "b")], false),
            &MulticamError::CutOrder { at: Micros(second) }.into(),
        );
    }
    let mut twice = vec![cut(S, "a"), cut(2 * S, "b")];
    for cut in &mut twice {
        cut.segment_id = "same".into();
    }
    bench.refuse(
        cut_list("cam", twice, false),
        &EditError::duplicate_segment("same"),
    );
    let outside = MulticamError::CutTime {
        at: Micros(12 * S),
        from: Micros(0),
        to: Micros(12 * S),
    };
    bench.refuse(
        cut_list("cam", vec![cut(S, "a"), cut(12 * S, "b")], true),
        &outside.into(),
    );
    let only = MulticamError::SoundOnly { angle: "t".into() };
    bench.refuse(cut_list("cam", vec![cut(S, "t")], false), &only.into());
}

/// `count` cuts over the 12 s clip, a cut at its start among them.
fn even(count: i64, names: &[&str]) -> Vec<AngleCut> {
    (0..count)
        .map(|n| {
            let name = names[usize::try_from(n).unwrap() % names.len()];
            cut(n * 12 * S / count, name)
        })
        .collect()
}

#[test]
fn two_hundred_cuts_are_one_request_and_are_rewritten_by_another() {
    let mut bench = filmed();
    let whole = bench.draft().clone();
    let list = even(200, &["a", "b", "c"]);
    bench.apply(cut_list("cam", list.clone(), false));
    let cuts = bench.cuts();
    assert_eq!(cuts.len(), 200);
    for (cut, (start, source, angle)) in list.iter().zip(&cuts) {
        assert!((start * 1e6 - cut.at.0 as f64).abs() < 0.5);
        assert!((start - source).abs() < 1e-9);
        assert_eq!(*angle, cut.angle);
    }
    assert_eq!(bench.segment("shot").target.start, Micros(12 * S));
    // Any of the cuts stands for the clip.
    bench.apply(cut_list(
        "cam-cut-77",
        vec![cut(0, "b"), cut(3 * S, "c")],
        true,
    ));
    assert_eq!(bench.cuts(), [(0.0, 0.0, "b"), (3.0, 3.0, "c")]);
    // Back to one cut, the clip is as it was made but for its id.
    bench.apply(cut_list("cam-cut-77", vec![cut(0, "a")], true));
    let mut draft = bench.draft().clone();
    let row = main_row(&draft);
    draft.tracks[row].segments[0].id = "cam".into();
    assert_eq!(draft, whole);
    // The ids it had can be used again.
    let mut again = cut(S, "b");
    again.segment_id = "right".into();
    bench.apply(cut_list("cam-cut-77", vec![again.clone()], true));
    bench.apply(cut_list("cam-cut-77", vec![again], true));
    assert_eq!(bench.cuts().len(), 2);
}

#[test]
fn a_trimmed_clip_is_cut_and_joined_where_it_plays() {
    let mut draft = filmed().draft().clone();
    let row = main_row(&draft);
    let clip = &mut draft.tracks[row].segments[0];
    clip.source_range = Some(TimeRange::new(2 * S, 7 * S));
    clip.target.duration = Micros(7 * S);
    draft.tracks[row].segments[1].target.start = Micros(7 * S);
    draft.duration = Micros(9 * S);
    let mut bench = Bench::new(draft);
    let whole = bench.draft().clone();
    bench.apply(cut_list("cam", vec![cut(S, "b"), cut(4 * S, "c")], false));
    assert_eq!(
        bench.cuts(),
        [(0.0, 2.0, "a"), (1.0, 3.0, "b"), (4.0, 6.0, "c")]
    );
    bench.apply(cut_list("cam", vec![cut(0, "a")], true));
    assert_eq!(bench.draft(), &whole);
}

#[test]
fn a_faster_clip_is_cut_and_joined_with_no_drift() {
    let mut bench = filmed();
    bench.given(Request::SetConstantSpeed {
        segment_id: "cam".into(),
        speed: 1.7,
    });
    let whole = bench.draft().clone();
    let length = bench.segment("cam").target.duration.0;
    let list: Vec<AngleCut> = (1..200)
        .map(|n| {
            cut(
                n * length / 200,
                ["b", "a"][usize::try_from(n % 2).unwrap()],
            )
        })
        .collect();
    bench.apply(cut_list("cam", list.clone(), false));
    let row = &bench.draft().tracks[main_row(bench.draft())].segments;
    for pair in row[..200].windows(2) {
        assert_eq!(end(&pair[0].target), pair[1].target.start.0);
        let (before, after) = (&pair[0].source_range, &pair[1].source_range);
        let gap = after.as_ref().unwrap().start.0 - end(before.as_ref().unwrap());
        assert!(gap.abs() <= 1, "{gap}");
        let plays = pair[1].target.start.0 as f64 * 1.7;
        assert!((after.as_ref().unwrap().start.0 as f64 - plays).abs() <= 2.0);
    }
    bench.apply(cut_list("cam", vec![cut(0, "a")], true));
    assert_eq!(
        bench.segment("cam"),
        &whole.tracks[main_row(&whole)].segments[0]
    );
}

#[test]
fn a_clip_on_a_curve_is_cut_and_joined_on_the_same_curve() {
    let mut bench = filmed();
    bench.given(curve("cam"));
    let whole = bench.draft().clone();
    let source = |draft: &Draft, at: i64| -> f64 {
        let row = &draft.tracks[main_row(draft)].segments;
        let clip = row
            .iter()
            .find(|clip| clip.target.start.0 <= at && at < end(&clip.target))
            .unwrap();
        let (_, points) = curve_points(draft, clip).unwrap();
        let share = (at - clip.target.start.0) as f64 / clip.target.duration.0 as f64;
        let range = clip.source_range.as_ref().unwrap();
        cutlass_model::curve_source_share(&points, share).unwrap() * range.duration.0 as f64
            + range.start.0 as f64
    };
    let length = bench.segment("cam").target.duration.0;
    let list: Vec<AngleCut> = (1..200).map(|n| cut(n * length / 200, "b")).collect();
    bench.apply(cut_list("cam", list, false));
    assert_eq!(bench.cuts().len(), 200);
    for n in 0..1000 {
        let at = n * length / 1000;
        let off = source(bench.draft(), at) - source(&whole, at);
        assert!(off.abs() < 20.0, "{at}: {off}");
    }
    bench.apply(cut_list("cam", vec![cut(0, "a")], true));
    let (_, before) = curve_points(&whole, &whole.tracks[main_row(&whole)].segments[0]).unwrap();
    let (_, after) = curve_points(bench.draft(), bench.segment("cam")).unwrap();
    assert_eq!(after.len(), before.len());
    for (a, b) in after.iter().zip(&before) {
        assert!((a.x - b.x).abs() < 1e-6 && (a.y - b.y).abs() < 1e-6);
    }
    // The curves of the cuts went with them.
    assert_eq!(
        bench.draft().materials.speeds.len(),
        whole.materials.speeds.len()
    );
}

#[test]
fn a_reversed_clip_is_cut_and_joined_backwards() {
    let mut bench = filmed();
    let reversed = |id: &str, on| Request::SetReverse {
        segment_id: id.into(),
        reverse: on,
        path: String::new(),
    };
    bench.given(reversed("cam", true));
    let whole = bench.draft().clone();
    bench.apply(cut_list(
        "cam",
        vec![cut(3 * S, "b"), cut(5 * S, "c")],
        false,
    ));
    // The first piece plays the end of the footage.
    assert_eq!(
        bench.cuts(),
        [(0.0, 9.0, "a"), (3.0, 7.0, "b"), (5.0, 0.0, "c")]
    );
    // Turned round alone, a cut still plays the one draft, and is not
    // joined with what plays the other way.
    bench.apply(reversed("cam-cut-2", false));
    assert_eq!(bench.draft().materials.drafts.len(), 1);
    bench.apply(reversed("cam-cut-2", true));
    bench.apply(cut_list("cam", vec![cut(0, "a")], true));
    assert_eq!(bench.draft(), &whole);
}

fn join(left: &str, right: &str) -> Request {
    Request::JoinCuts {
        left_id: left.into(),
        right_id: right.into(),
    }
}

#[test]
fn one_cut_is_taken_back_out_and_the_others_stay() {
    let mut bench = filmed();
    let whole = bench.draft().clone();
    let ids = |bench: &Bench, id: &str| -> Vec<String> {
        let run = cut_run(bench.draft(), &id.into());
        run.iter().map(ToString::to_string).collect()
    };
    let list = vec![cut(2 * S, "b"), cut(5 * S, "c"), cut(8 * S, "b")];
    bench.given(cut_list("cam", list, false));
    assert_eq!(
        ids(&bench, "cam-cut-2"),
        ["cam", "cam-cut-1", "cam-cut-2", "cam-cut-3"]
    );
    assert!(ids(&bench, "shot").is_empty() && ids(&bench, "gone").is_empty());
    bench.apply(join("cam-cut-1", "cam-cut-2"));
    assert_eq!(
        bench.cuts(),
        [(0.0, 0.0, "a"), (2.0, 2.0, "b"), (8.0, 8.0, "b")]
    );
    // Not in that order, not neighbours, and not itself.
    for (left, right) in [
        ("cam-cut-1", "cam"),
        ("cam", "cam-cut-3"),
        ("cam", "cam"),
        ("cam-cut-3", "cam"),
    ] {
        let why = MulticamError::Unjoined {
            left: left.into(),
            right: right.into(),
        };
        bench.refuse(join(left, right), &why.into());
    }
    let why = MulticamError::NotMulticam {
        clip: "shot".into(),
    };
    bench.refuse(join("cam-cut-3", "shot"), &why.into());
    // One changed by itself has something a join would lose.
    bench.given(Request::SetVolume {
        segment_id: "cam-cut-3".into(),
        volume: 0.25,
    });
    assert_eq!(ids(&bench, "cam"), ["cam", "cam-cut-1"]);
    let why = MulticamError::Unjoined {
        left: "cam-cut-1".into(),
        right: "cam-cut-3".into(),
    };
    bench.refuse(join("cam-cut-1", "cam-cut-3"), &why.into());
    bench.given(Request::SetVolume {
        segment_id: "cam-cut-3".into(),
        volume: 1.0,
    });
    bench.given(join("cam-cut-1", "cam-cut-3"));
    bench.apply(join("cam", "cam-cut-1"));
    assert_eq!(bench.draft(), &whole);
}

#[test]
fn a_joined_cut_keeps_its_links() {
    let mut bench = captioned(true);
    bench.given(create(all()));
    let linked = owners(&bench);
    bench.given(cut_list("cam", vec![cut(4 * S, "b")], false));
    bench.apply(join("cam", "cam-cut-1"));
    assert_eq!(owners(&bench), linked);
}

#[test]
fn joining_stops_at_a_cut_that_was_changed() {
    let mut bench = filmed();
    bench.given(cut_list("cam", even(6, &["a", "b"]), false));
    bench.given(Request::SetVolume {
        segment_id: "cam-cut-3".into(),
        volume: 0.25,
    });
    bench.apply(cut_list("cam", vec![cut(S, "c")], true));
    // 0 to 6 s was joined and cut at 1 s; the quiet cut and those after it
    // stay.
    assert_eq!(
        bench.cuts(),
        [
            (0.0, 0.0, "a"),
            (1.0, 1.0, "c"),
            (6.0, 6.0, "b"),
            (8.0, 8.0, "a"),
            (10.0, 10.0, "b")
        ]
    );
    let outside = MulticamError::CutTime {
        at: Micros(7 * S),
        from: Micros(0),
        to: Micros(6 * S),
    };
    bench.refuse(
        cut_list("cam", vec![cut(7 * S, "c")], true),
        &outside.into(),
    );
}

#[test]
fn markers_and_keys_come_through_a_cut_and_a_join() {
    let mut bench = filmed();
    for at in [S, 5 * S, 9 * S] {
        bench.given(Request::AddTimeMark {
            segment_id: Some("cam".into()),
            at: Micros(at),
            color: "#ff0000".to_owned(),
            material_id: "marks".into(),
        });
    }
    for offset in [0, 10 * S] {
        bench.given(Request::AddKeyframe {
            segment_id: "cam".into(),
            offset: Micros(offset),
            properties: Vec::new(),
        });
    }
    let whole = bench.draft().clone();
    let marks = |draft: &Draft| -> Vec<i64> {
        let mut times: Vec<i64> = cutlass_model::visible_marks(draft)
            .iter()
            .map(|mark| mark.time.0)
            .collect();
        times.sort_unstable();
        times
    };
    assert_eq!(marks(&whole), [S, 5 * S, 9 * S]);
    bench.apply(cut_list(
        "cam",
        vec![cut(4 * S, "b"), cut(8 * S, "c")],
        false,
    ));
    assert_eq!(marks(bench.draft()), [S, 5 * S, 9 * S]);
    bench.apply(cut_list("cam", vec![cut(0, "a")], true));
    assert_eq!(marks(bench.draft()), [S, 5 * S, 9 * S]);
    let (joined, first) = (
        bench.segment("cam").clone(),
        &whole.tracks[main_row(&whole)].segments[0],
    );
    assert_eq!(joined.common_keyframes, first.common_keyframes);
    assert_eq!(bench.draft().materials.time_marks.len(), 1);
}

#[test]
fn what_is_linked_to_the_clip_stays_whole_and_follows_its_cut() {
    let mut draft = filmed().draft().clone();
    let mut song = Track::main("song");
    song.kind = TrackType::Audio;
    draft.materials.audios.push(MaterialAudio {
        id: "m-song".into(),
        path: "/song.wav".to_owned(),
        duration: Micros(60 * S),
        ..MaterialAudio::default()
    });
    for (id, start) in [("early", S), ("late", 6 * S)] {
        let mut sound = clip(id, start, 4 * S);
        sound.material_id = "m-song".into();
        song.segments.push(sound);
    }
    draft.tracks.push(song);
    let mut bench = Bench::new(draft);
    for dependent in ["early", "late"] {
        bench.given(Request::Link {
            owner: "cam".into(),
            dependent: dependent.into(),
        });
    }
    bench.given(Request::AddEffect {
        track_id: "fx".into(),
        segment_id: "shake".into(),
        material_id: "m-shake".into(),
        start: Micros(7 * S),
        duration: Micros(S),
        effect_id: "recipe/shake".to_owned(),
    });
    bench.given(Request::BindEffect {
        segment_id: "shake".into(),
        clip: Some("cam".into()),
    });
    let song = bench.row("song");
    bench.apply(cut_list(
        "cam",
        vec![cut(3 * S, "b"), cut(5 * S, "c")],
        false,
    ));
    assert_eq!(bench.row("song"), song);
    let pairs = |bench: &Bench| -> Vec<(String, String)> {
        let mut pairs: Vec<_> = bench
            .draft()
            .relationships
            .iter()
            .flat_map(|relationship| &relationship.id_to_id)
            .map(|LinkPair { owner, dependent }| (owner.to_string(), dependent.to_string()))
            .collect();
        pairs.sort();
        pairs
    };
    let pair = |owner: &str, dependent: &str| (owner.to_owned(), dependent.to_owned());
    assert_eq!(
        pairs(&bench),
        [pair("cam", "early"), pair("cam-cut-2", "late")]
    );
    assert_eq!(
        bench.segment("shake").bound_clip(),
        Some("cam-cut-2".into())
    );
    bench.apply(cut_list("cam", vec![cut(0, "a")], true));
    assert_eq!(bench.row("song"), song);
    assert_eq!(pairs(&bench), [pair("cam", "early"), pair("cam", "late")]);
    assert_eq!(bench.segment("shake").bound_clip(), Some("cam".into()));
}

#[test]
fn the_sound_choice_is_kept_with_the_mute_marks_inside() {
    let mut bench = filmed();
    bench.given(cut_list("cam", vec![cut(6 * S, "b")], false));
    bench.apply(sound(Some("b"), false));
    let heard = |bench: &Bench| -> Vec<String> {
        let muted = bench.muted();
        let heard = muted.iter().filter(|(_, muted)| !muted);
        heard.map(|(name, _)| (*name).to_owned()).collect()
    };
    assert_eq!(heard(&bench), ["Camera 2"]);
    bench.apply(sound(None, true));
    assert_eq!(bench.cams().sound.as_deref(), Some("b"));
    assert!(bench.cams().follow);
    bench.apply(sound(Some("t"), false));
    assert!(!bench.cams().follow);
    assert_eq!(heard(&bench), ["Sound 4"]);
    bench.refuse(sound(Some("z"), false), &no_angle("z"));
}

#[test]
fn a_camera_muted_for_a_recorder_is_turned_back_up_when_it_is_asked_for() {
    let muted = || {
        let mut bench = Bench::new(footage(true));
        for id in ["one", "two"] {
            bench.given(Request::SetVolume {
                segment_id: id.into(),
                volume: 0.4,
            });
            bench.given(Request::SetVolume {
                segment_id: id.into(),
                volume: 0.0,
            });
        }
        // Keyed down to nothing is as silent, and keyed up is not.
        let keyed = |id: &str, points: &[(i64, f64)]| Request::SetKeyframes {
            segment_id: id.into(),
            keyframes: vec![volume_group(points)],
        };
        bench.given(keyed("two", &[(0, 0.0), (S, 0.0)]));
        bench.given(keyed("three", &[(0, 0.0), (S, 0.7)]));
        bench
    };
    let volume = |bench: &Bench, id: &str| {
        let row = &bench.cams().angle(id).unwrap().track;
        let mut rows = bench.inside().tracks.iter();
        let clip = &rows.find(|r| r.id == *row).unwrap().segments[0];
        (clip.volume, volume_points(clip).len())
    };
    let made = |sound: Option<&str>, follow: bool| {
        let mut bench = muted();
        bench.apply(Request::CreateMulticam {
            segment_id: "cam".into(),
            material_id: "cams".into(),
            angles: all(),
            angle: None,
            sound: sound.map(str::to_owned),
            follow,
        });
        bench
    };
    // Nothing is turned up by itself, or for the recorder.
    let mut bench = made(None, false);
    assert_eq!(bench.cams().sound.as_deref(), Some("t"));
    let quiet = |bench: &Bench| {
        let cams = bench.cams();
        ["a", "b", "c", "t"].map(|id| cams.turned_down(bench.inside(), id))
    };
    assert_eq!(quiet(&bench), [true, true, false, false]);
    bench.apply(sound(Some("a"), false));
    assert_eq!(quiet(&bench), [false, true, false, false]);
    assert!((volume(&bench, "a").0 - 0.4).abs() < 1e-9);
    bench.apply(sound(None, true));
    assert_eq!(quiet(&bench), [false; 4]);
    assert_eq!(volume(&bench, "b").1, 0);
    assert_eq!(volume(&bench, "c").1, 2, "one that sounds is left alone");
    // Asked for when the clip is made.
    assert_eq!(quiet(&made(Some("b"), false)), [true, false, false, false]);
    assert_eq!(quiet(&made(None, true)), [false; 4]);
}

#[test]
fn an_angle_is_renamed_for_every_cut() {
    let mut bench = filmed();
    bench.apply(rename("b", "  Close   up "));
    assert_eq!(bench.cams().angles[1].name, "Close up");
    assert_eq!(bench.inside().tracks[1].name, "Close up");
    bench.apply(rename("b", &"é".repeat(100)));
    assert_eq!(bench.cams().angles[1].name.chars().count(), 80);
    bench.apply(rename("b", " "));
    assert_eq!(bench.cams().angles[1].name, "Camera 2");
    bench.refuse(rename("z", "x"), &no_angle("z"));
}

#[test]
fn sliding_an_angle_before_0_leaves_what_the_others_show() {
    let mut bench = filmed();
    bench.given(cut_list("cam", even(12, &["a", "b", "c"]), false));
    let before: Vec<_> = ["a", "c", "t"].map(|id| played(&bench, id)).into();
    let b = played(&bench, "b");
    let row = bench.row("main");
    bench.apply(slide("b", -5 * S));
    // It started at 3 s, so everything inside moved 2 s and the cuts too.
    assert_eq!(bench.inner("cams-b"), [span("two", 0.0, 8.0)]);
    assert_eq!(bench.inner("cams-a"), [span("one", 3.0, 13.0)]);
    assert_eq!(bench.inside().duration, Micros(14 * S));
    assert_eq!(bench.row("main"), row);
    assert_eq!(bench.cuts()[0], (0.0, 2.0, "a"));
    let after: Vec<_> = ["a", "c", "t"].map(|id| played(&bench, id)).into();
    assert_eq!(after, before);
    assert_ne!(played(&bench, "b"), b);
    let slid = &bench.cams().angles[1];
    assert_eq!((slid.sync.as_str(), slid.confidence), ("hand", None));
    // Back again, all is where it was.
    bench.apply(slide("b", 5 * S));
    assert_eq!(bench.cuts()[0], (0.0, 0.0, "a"));
    assert_eq!(bench.inner("cams-a"), [span("one", 1.0, 11.0)]);
    assert_eq!(played(&bench, "b"), b);
    // Nothing is made of sliding by nothing.
    let same = bench.draft().clone();
    bench.given(slide("b", 0));
    assert_eq!(bench.draft(), &same);
    bench.refuse(slide("z", S), &no_angle("z"));
    bench.refuse(slide("b", i64::MIN), &EditError::TooLong);
}

#[test]
fn a_cropped_cut_keeps_step_with_the_others() {
    let mut bench = filmed();
    bench.given(cut_list("cam", vec![cut(6 * S, "b")], false));
    let crop = cutlass_model::Crop {
        upper_left_x: 0.25,
        lower_left_x: 0.25,
        ..cutlass_model::Crop::default()
    };
    bench.given(Request::SetCrop {
        segment_id: "cam-cut-1".into(),
        crop,
    });
    assert_eq!(bench.draft().materials.drafts.len(), 2);
    bench.apply(slide("b", -5 * S));
    bench.apply(rename("b", "Close"));
    bench.apply(sound(Some("a"), false));
    let drafts = &bench.draft().materials.drafts;
    assert_eq!(drafts[0].multicam, drafts[1].multicam);
    assert_eq!(bench.cuts(), [(0.0, 2.0, "a"), (6.0, 8.0, "b")]);
    for draft in drafts {
        assert_eq!(
            spans(draft.draft.as_deref().unwrap(), "cams-a"),
            [span("one", 3.0, 13.0)]
        );
    }
}

#[test]
fn an_inside_without_an_angles_row_drops_the_angle() {
    let mut bench = filmed();
    bench.given(cut_list(
        "cam",
        vec![cut(4 * S, "b"), cut(8 * S, "c")],
        false,
    ));
    bench.given(sound(Some("b"), false));
    let mut inside = bench.inside().clone();
    inside.tracks.retain(|row| row.id.as_str() != "cams-b");
    let store = |inside: Draft| Request::SetInside {
        material_id: "cams".into(),
        inside: Box::new(inside),
    };
    bench.apply(store(inside.clone()));
    let ids: Vec<&str> = bench.cams().angles.iter().map(|a| a.id.as_str()).collect();
    assert_eq!(ids, ["a", "c", "t"]);
    assert_eq!(bench.cams().sound, None);
    assert_eq!(bench.segment("cam-cut-1").angle, None);
    let shown = bench.cams().shown(bench.inside(), None).unwrap();
    assert_eq!(shown.id, "a");
    assert_eq!(bench.segment("cam-cut-2").angle.as_deref(), Some("c"));
    // One row is heard, and only one.
    assert_eq!(bench.muted().iter().filter(|(_, muted)| !muted).count(), 1);
    // With none of their clips left it is a plain compound clip.
    for row in &mut inside.tracks {
        row.id = format!("new-{}", row.id).as_str().into();
        for clip in &mut row.segments {
            clip.id = format!("new-{}", clip.id).as_str().into();
        }
    }
    bench.apply(store(inside));
    assert_eq!(bench.draft().materials.drafts[0].multicam, None);
    assert_eq!(bench.segment("cam").angle, None);
}

/// What Back stores after `edits` were made in the open clip.
fn edited_inside(bench: &Bench, edits: &[Request]) -> Request {
    let mut open = Session::open(bench.inside().clone());
    open.apply(0, edits).unwrap();
    Request::SetInside {
        material_id: "cams".into(),
        inside: Box::new(open.draft().clone()),
    }
}

fn to_new_row(clip: &str, start: i64) -> Vec<Request> {
    vec![
        Request::InsertTrack {
            track_id: "stray".into(),
            kind: TrackType::Video,
        },
        Request::Move {
            segment_id: clip.into(),
            track_id: "stray".into(),
            start: Micros(start),
        },
    ]
}

/// The clips cut `id` draws, and those it sounds.
fn plays_of(bench: &Bench, id: &str) -> (Vec<String>, Vec<String>) {
    let segment = bench.segment(id);
    let rows = PlayedRows::of(&bench.draft().materials.drafts[0], segment);
    let on = |played: &dyn Fn(&Track) -> bool| {
        let rows = bench.inside().tracks.iter().filter(|row| played(row));
        rows.flat_map(|row| &row.segments)
            .map(|clip| clip.id.to_string())
            .collect()
    };
    (on(&|row| rows.drawn(row)), on(&|row| rows.heard(row)))
}

#[test]
fn a_clip_dragged_off_its_angles_row_inside_goes_back_on_it() {
    // The third camera's row is the main one inside, which stays when it is
    // empty; the others go with their last clip.
    for (id, clip) in [("a", "one"), ("b", "two"), ("c", "three")] {
        let mut bench = filmed();
        bench.given(cut_list(
            "cam",
            vec![cut(4 * S, "b"), cut(8 * S, "c")],
            false,
        ));
        let ids = ["cam", "cam-cut-1", "cam-cut-2"];
        let before = ids.map(|cut| plays_of(&bench, cut));
        let edits = to_new_row(clip, 4 * S);
        bench.apply(edited_inside(&bench, &edits));
        assert_eq!(bench.cams().angles.len(), 4, "{clip}");
        assert_eq!(ids.map(|cut| plays_of(&bench, cut)), before, "{clip}");
        let row = &bench.cams().angle(id).unwrap().track;
        let row = bench.inside().tracks.iter().find(|r| r.id == *row).unwrap();
        assert_eq!(row.segments[0].id.as_str(), clip);
        // It keeps the time it was moved to.
        assert_eq!(row.segments[0].target.start, Micros(4 * S));
        assert_eq!(row.name, bench.cams().angle(id).unwrap().name);
        assert_eq!(bench.inside().tracks.len(), 4, "{clip}");
    }
}

#[test]
fn a_clip_dragged_off_beside_something_else_leaves_that_on_every_angle() {
    let mut bench = filmed();
    let before = plays_of(&bench, "cam");
    let mut edits = to_new_row("two", 4 * S);
    let mut inside = bench.inside().clone();
    let mut logo = clip("logo", 0, S);
    logo.material_id = "m-one".into();
    let mut row = Track::main("logos");
    row.flag = TrackFlag::SubVideo;
    row.segments.push(logo);
    inside.tracks.insert(0, row);
    bench.given(Request::SetInside {
        material_id: "cams".into(),
        inside: Box::new(inside),
    });
    edits.remove(0);
    let Request::Move { track_id, .. } = &mut edits[0] else {
        unreachable!()
    };
    *track_id = "logos".into();
    bench.apply(edited_inside(&bench, &edits));
    assert_eq!(bench.cams().angles.len(), 4);
    assert_eq!(bench.inner("logos"), [span("logo", 0.0, 1.0)]);
    let (drawn, sounds) = plays_of(&bench, "cam");
    assert_eq!(drawn, [vec!["logo".to_owned()], before.0].concat());
    assert_eq!(sounds, [vec!["logo".to_owned()], before.1].concat());
}

#[test]
fn an_angle_whose_clip_was_deleted_inside_goes_with_it() {
    for (id, clip) in [("a", "one"), ("c", "three")] {
        let mut bench = filmed();
        bench.given(cut_list("cam", vec![cut(4 * S, id)], false));
        bench.apply(edited_inside(
            &bench,
            &[Request::Remove {
                segment_id: clip.into(),
            }],
        ));
        assert!(bench.cams().angle(id).is_none(), "{id}");
        assert_eq!(bench.cams().angles.len(), 3);
    }
}

#[test]
fn a_clip_given_to_another_angle_inside_stays_there() {
    let mut bench = filmed();
    let row = bench.cams().angle("a").unwrap().track.clone();
    bench.apply(edited_inside(
        &bench,
        &[Request::Move {
            segment_id: "two".into(),
            track_id: row.clone(),
            start: Micros(20 * S),
        }],
    ));
    assert!(bench.cams().angle("b").is_none());
    assert_eq!(bench.inner(row.as_str()).len(), 2);
}

#[test]
fn ungrouping_silences_the_shown_camera_whichever_name_its_volume_keys_have() {
    for name in [VOLUME_KEY, "volume"] {
        let mut group = volume_group(&[(0, 0.8)]);
        name.clone_into(&mut group.property_type);
        let mut bench = Bench::new(footage(true));
        bench.given(Request::SetKeyframes {
            segment_id: "one".into(),
            keyframes: vec![group],
        });
        bench.given(create(all()));
        bench.given(set("cam", "a"));
        bench.apply(Request::Ungroup {
            segment_id: "cam".into(),
        });
        let one = bench.segment("one");
        assert!(one.volume.abs() < 1e-9);
        assert!(volume_keys(one).is_empty(), "{name}");
    }
}

#[test]
fn ungrouping_keeps_the_picture_and_the_sound() {
    let mut bench = filmed();
    bench.given(set("cam", "b"));
    bench.apply(Request::Ungroup {
        segment_id: "cam".into(),
    });
    // The magnet packs what comes back on the main row.
    assert_eq!(
        bench.row("main"),
        [span("two", 0.0, 8.0), span("shot", 8.0, 10.0)]
    );
    let row = |id: &str| {
        let rows = bench.draft().tracks.iter();
        rows.into_iter().find(|row| row.id.as_str() == id).unwrap()
    };
    for hidden in ["cam-cams-a", "cam-cams-c"] {
        assert!(row(hidden).attribute.contains(TrackAttribute::HIDE));
        assert!(row(hidden).attribute.is_muted());
    }
    assert!(!row("cam-cams-t").attribute.is_muted());
    let two = bench.segment("two");
    assert!(two.volume.abs() < 1e-9);
    assert!(
        two.common_keyframes
            .iter()
            .all(|k| k.property_type != VOLUME_KEY)
    );
}

#[test]
fn ungrouping_a_clip_that_follows_leaves_the_shown_angle_its_sound() {
    let mut bench = filmed();
    bench.given(sound(None, true));
    bench.apply(Request::Ungroup {
        segment_id: "cam".into(),
    });
    assert!((bench.segment("one").volume - 1.0).abs() < 1e-9);
    let rows = bench.draft().tracks.iter();
    for row in rows.filter(|row| !row.is_main()) {
        assert!(row.attribute.is_muted(), "{}", row.id);
    }
    let mains = bench.draft().tracks.iter().filter(|row| row.is_main());
    assert_eq!(mains.count(), 1);
}

#[test]
fn a_clip_that_names_no_footage_range_slides_too() {
    let mut draft = filmed().draft().clone();
    let row = main_row(&draft);
    draft.tracks[row].segments[0].source_range = None;
    let mut bench = Bench::new(draft);
    // The recorder is the one that starts first.
    bench.apply(slide("t", -S));
    assert_eq!(bench.cuts(), [(0.0, 1.0, "a")]);
    assert_eq!(bench.inner("cams-a"), [span("one", 2.0, 12.0)]);
    // Later, the others keep their places and the cuts too.
    bench.apply(slide("t", 4 * S));
    assert_eq!(bench.cuts(), [(0.0, 0.0, "a")]);
    assert_eq!(bench.inner("cams-a"), [span("one", 1.0, 11.0)]);
    assert_eq!(bench.inner("cams-t"), [span("tape", 3.0, 15.0)]);
}

#[test]
fn an_angle_locked_inside_does_not_slide() {
    let mut draft = filmed().draft().clone();
    let inside = draft.materials.drafts[0].draft.as_deref_mut().unwrap();
    let mark = &mut inside.tracks[1].attribute;
    *mark = TrackAttribute(mark.0 | TrackAttribute::LOCK);
    let mut bench = Bench::new(draft);
    bench.refuse(slide("b", S), &EditError::LockedTrack);
    bench.apply(slide("a", S));
}

#[test]
fn the_most_cuts_are_made_and_rewritten() {
    let mut bench = filmed();
    bench.given(curve("cam"));
    let length = bench.segment("cam").target.duration.0;
    let count = i64::try_from(MAX_ANGLE_CUTS).unwrap();
    let list = |names: [&str; 2]| -> Vec<AngleCut> {
        (0..count)
            .map(|n| cut(n * length / count, names[usize::try_from(n % 2).unwrap()]))
            .collect()
    };
    bench.given(cut_list("cam", list(["a", "b"]), false));
    bench.given(cut_list("cam", list(["b", "c"]), true));
    assert_eq!(bench.cuts().len(), MAX_ANGLE_CUTS);
}

/// How long the quickest of a few tries at `count` cuts takes.
fn time_to_cut(count: i64) -> std::time::Duration {
    let list = even(count, &["a", "b"]);
    let tries = (0..5).map(|_| {
        let mut draft = filmed().draft().clone();
        let started = std::time::Instant::now();
        cut_angles(&mut draft, &"cam".into(), &list, false).unwrap();
        let took = started.elapsed();
        let row = &draft.tracks[main_row(&draft)].segments;
        assert!(row.is_sorted_by_key(|segment| segment.target.start.0));
        assert_eq!(row.len() as i64, count + 1, "and the clip after them");
        took
    });
    tries.min().unwrap()
}

#[test]
fn a_cut_costs_no_more_in_a_long_list_than_in_a_short_one() {
    // Ten times the cuts is ten times the work. Moving the later pieces
    // along for each cut made it eighty times.
    let (short, long) = (time_to_cut(500), time_to_cut(5_000));
    assert!(long < short * 25, "{short:?} for 500, {long:?} for 5000");
}

/// Half a second of words heard from the clip `of` at `start`, linked to it.
fn caption(id: &str, of: &str, start: i64) -> Request {
    Request::AddCaption {
        source_id: of.into(),
        track_id: "words".into(),
        segment_id: id.into(),
        material_id: format!("m-{id}").as_str().into(),
        words: cutlass_model::WordColumns {
            text: vec![id.to_owned()],
            start_time: vec![0],
            end_time: vec![500],
            ..cutlass_model::WordColumns::default()
        },
        span: Some(Box::new(TimeRange::new(start, S / 2))),
        face: String::new(),
        heard: None,
    }
}

/// [`footage`] with captions heard from cameras one, two and three.
fn captioned(magnet: bool) -> Bench {
    let mut bench = Bench::new(footage(magnet));
    for (id, of, start) in [
        ("hello", "one", S),
        ("there", "one", 3 * S / 2),
        ("over", "three", 2 * S),
        ("later", "two", 12 * S),
    ] {
        bench.given(caption(id, of, start));
    }
    bench
}

fn owners(bench: &Bench) -> Vec<(String, String)> {
    let mut pairs: Vec<_> = bench
        .draft()
        .relationships
        .iter()
        .flat_map(|relationship| &relationship.id_to_id)
        .map(|pair| (pair.dependent.to_string(), pair.owner.to_string()))
        .collect();
    pairs.sort();
    pairs
}

#[test]
fn captions_stay_with_the_words_of_the_camera_they_were_heard_from() {
    for magnet in [true, false] {
        let mut bench = captioned(magnet);
        if !magnet {
            // Room for the clip, which starts where camera one did.
            bench.given(Request::Remove {
                segment_id: "shot".into(),
            });
        }
        // The recorder started a second before camera one, at 0 on the
        // timeline, so camera one plays a second later than it did.
        bench.apply(create(all()));
        assert_eq!(bench.segment("cam").target.start, Micros(0));
        assert_eq!(bench.inner("cams-a"), [span("one", 1.0, 11.0)]);
        // Two seconds into camera two, which plays from 3 s, and a second
        // into camera three, from 4 s: both at 5 s, on two rows.
        assert_eq!(
            bench.row("words"),
            [
                span("hello", 2.0, 2.5),
                span("there", 2.5, 3.0),
                span("over", 5.0, 5.5)
            ]
        );
        assert_eq!(bench.row("words-2"), [span("later", 5.0, 5.5)]);
        let all: Vec<_> = ["hello", "later", "over", "there"]
            .map(|id| (id.to_owned(), "cam".to_owned()))
            .into();
        assert_eq!(owners(&bench), all);
    }
}

#[test]
fn captions_do_not_move_while_links_are_off_and_are_linked_to_the_clip() {
    let mut bench = captioned(true);
    let mut settings = bench.session.linkage();
    settings.enabled = false;
    bench.session.set_linkage(settings);
    let words = bench.row("words");
    bench.apply(create(all()));
    assert_eq!(bench.row("words"), words);
    assert!(owners(&bench).iter().all(|(_, owner)| owner == "cam"));
    assert_eq!(owners(&bench).len(), 4);
}

#[test]
fn a_song_that_began_before_its_camera_keeps_step_from_the_timelines_start() {
    let mut draft = footage(true);
    draft.tracks[2].segments[0].target.start = Micros(8 * S);
    let mut song = clip("song", 0, 12 * S);
    song.material_id = "m-tape".into();
    let mut row = Track::main("songs");
    row.kind = TrackType::Audio;
    row.segments.push(song);
    draft.tracks.push(row);
    let mut bench = Bench::new(draft);
    bench.given(Request::Link {
        owner: "two".into(),
        dependent: "song".into(),
    });
    // Camera two goes from 10 s to 2 s, and the song 8 s back with it.
    let angles = vec![angle("a", &[("one", 0)]), angle("b", &[("two", 2 * S)])];
    bench.apply(create(angles));
    assert_eq!(bench.row("songs"), [span("song", 0.0, 4.0)]);
    let song = bench.segment("song");
    assert_eq!(song.source_range, Some(TimeRange::new(8 * S, 4 * S)));
}

#[test]
fn a_locked_row_of_captions_refuses_the_clip() {
    let mut bench = captioned(true);
    bench.given(lock("words"));
    bench.refuse(create(all()), &EditError::LockedTrack);
}

#[test]
fn the_picture_stays_where_it_was_when_there_is_room_before_it() {
    let angles = |early: i64| vec![angle("c", &[("three", 0)]), angle("t", &[("tape", -early)])];
    // Camera three is at 1 s with nothing on its row, so half a second of
    // the recorder fits before it.
    let mut bench = Bench::new(footage(true));
    bench.apply(create(angles(S / 2)));
    assert_eq!(bench.row("over"), [span("cam", 0.5, 12.5)]);
    assert_eq!(bench.inner("cams-c"), [span("three", 0.5, 6.5)]);
    // Two seconds do not.
    let mut bench = Bench::new(footage(true));
    bench.apply(create(angles(2 * S)));
    assert_eq!(bench.row("over"), [span("cam", 1.0, 13.0)]);
    assert_eq!(bench.inner("cams-c"), [span("three", 2.0, 8.0)]);
}

#[test]
fn a_recorder_that_leaves_much_of_the_clip_silent_is_not_chosen_by_itself() {
    let heard = |seconds: i64| {
        let mut draft = footage(true);
        draft.tracks[2].segments[0] = clip("tape", 0, seconds * S);
        let mut bench = Bench::new(draft);
        let angles = vec![angle("a", &[("one", 0)]), angle("t", &[("tape", 0)])];
        bench.apply(create(angles));
        bench.cams().sound.clone()
    };
    assert_eq!(heard(8).as_deref(), Some("t"));
    assert_eq!(heard(7).as_deref(), Some("a"));
}

/// That ten times `count` takes less than forty times as long, where going
/// over all of them for each takes nearer a hundred. Other work on the
/// machine only ever adds time, so the quickest try of each is compared, and
/// a few more are made before it is called slow.
fn grows_with_the_count(time: impl Fn(i64) -> std::time::Duration, count: i64) {
    let (mut short, mut long) = (time(count), time(10 * count));
    for _ in 0..6 {
        if long < short * 40 {
            return;
        }
        short = short.min(time(count));
        long = long.min(time(10 * count));
    }
    panic!("{short:?} for {count}, {long:?} for ten times as many");
}

/// How long it takes to make a clip of two cameras with `count` captions
/// that move with the first.
fn time_to_bring(count: i64) -> std::time::Duration {
    let mut made = Bench::new(footage(true));
    made.given(caption("hello", "one", S));
    let mut draft = made.draft().clone();
    let mut words = made.segment("hello").clone();
    let mut rows = draft.tracks.iter_mut();
    let row = rows.find(|row| row.id.as_str() == "words").unwrap();
    row.segments.clear();
    draft.relationships[0].id_to_id.clear();
    for at in 0..count {
        words.id = format!("words-{at}").into();
        words.target = TimeRange::new(at * 10 * S / count, 10 * S / count);
        row.segments.push(words.clone());
        draft.relationships[0].id_to_id.push(LinkPair {
            owner: "one".into(),
            dependent: words.id.clone(),
        });
    }
    // Camera one plays a second later than it did, and so do its captions.
    let angles = vec![angle("b", &[("two", 0)]), angle("a", &[("one", S)])];
    let tries = (0..3).map(|_| {
        let mut bench = Bench::new(draft.clone());
        let started = std::time::Instant::now();
        bench.given(create(angles.clone()));
        let took = started.elapsed();
        let row = &bench.row("words");
        assert_eq!(row.len() as i64, count);
        assert_eq!(bench.segment("words-0").target.start, Micros(S));
        took
    });
    tries.min().unwrap()
}

#[test]
fn many_captions_are_brought_along_without_copying_their_row_for_each() {
    grows_with_the_count(time_to_bring, 200);
}

#[test]
fn a_camera_told_to_be_silent_is_not_heard_and_telling_is_no_step() {
    let mut bench = filmed();
    let (revision, steps) = (bench.session.revision(), bench.session.recorded_steps());
    let could_undo = bench.session.can_undo();
    bench.given(sound(Some("b"), false));
    bench.session.undo().unwrap();
    let revision_now = bench.session.revision();
    assert_eq!(revision_now, revision + 2);
    bench.session.note_silent(|video| video.path == "/two.mp4");
    assert_eq!(bench.session.revision(), revision_now);
    assert_eq!(bench.session.recorded_steps(), steps);
    assert_eq!(bench.session.can_undo(), could_undo);
    // The steps on both sides of it still fit.
    bench.session.redo().unwrap();
    bench.session.undo().unwrap();
    // In the clip, and in the library a clip is made from.
    let why = MulticamError::Silent {
        angle: "b".to_owned(),
    };
    bench.refuse(sound(Some("b"), false), &why.into());
    let videos = &bench.draft().materials.videos;
    let two = videos.iter().find(|video| video.path == "/two.mp4");
    assert!(two.is_none_or(|video| video.no_sound));
    bench.apply(sound(Some("a"), false));
}

#[test]
fn a_cut_changed_since_it_was_made_is_found_from_either_side() {
    let changed = |bench: &Bench, id: &str| {
        let found = changed_cut(bench.draft(), &id.into());
        found.map(|id| id.to_string())
    };
    let list = || cut_list("cam", vec![cut(4 * S, "b"), cut(8 * S, "a")], false);
    let mut bench = filmed();
    assert_eq!(changed(&bench, "cam"), None);
    bench.given(list());
    for id in ["cam", "cam-cut-1", "cam-cut-2", "shot", "gone"] {
        assert_eq!(changed(&bench, id), None, "{id}");
    }
    let changes = [
        Request::SetVolume {
            segment_id: "cam-cut-2".into(),
            volume: 0.5,
        },
        Request::SetConstantSpeed {
            segment_id: "cam-cut-2".into(),
            speed: 2.0,
        },
        Request::SetReverse {
            segment_id: "cam-cut-2".into(),
            reverse: true,
            path: String::new(),
        },
    ];
    for change in changes {
        let mut bench = filmed();
        bench.given(list());
        bench.given(change.clone());
        // The two before it are one clip still, and it starts the third.
        for id in ["cam", "cam-cut-1", "cam-cut-2"] {
            let found = changed(&bench, id);
            assert_eq!(found.as_deref(), Some("cam-cut-2"), "{id} {change:?}");
        }
    }
    // One whose end was cut away does not meet the next in the footage.
    let mut bench = filmed();
    bench.given(list());
    bench.given(Request::Remove {
        segment_id: "cam-cut-1".into(),
    });
    assert_eq!(changed(&bench, "cam"), None);
}
