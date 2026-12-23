//! A multi-camera clip plays the angle each of its cuts shows, and the
//! sound its material says, wherever a compound clip is gone into.

use cutlass_codec::access::{ChannelLayout, Pcm};
use cutlass_engine::{ClipPcm, ClockKind, ReaderFactory};
use cutlass_model::{
    Angle, Draft, LinkPair, MaterialAudio, MaterialColorConfig, MaterialDraft, MaterialTransition,
    MaterialVideo, MaterialVideoEffect, Micros, Multicam, Segment, TimeRange, Track, TrackType,
};
use cutlass_renderer_software::SoftwareDevice;

use crate::frame::{Snapshot, frame};
use crate::media::OpenClips;
use crate::{MixWindow, audio_slice, nested_clips, recipe_effect_clips};

const SECOND: i64 = 1_000_000;
const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const NOTHING: [u8; 4] = [0; 4];

/// One camera's row: a flat colour with the camera's sound beside it, over
/// each of `spans`.
fn camera(inside: &mut Draft, name: &str, color: &str, spans: &[(i64, i64)]) {
    inside.materials.material_colors.push(MaterialColorConfig {
        id: color.into(),
        is_color_clip: true,
        solid_color: color.to_owned(),
        ..MaterialColorConfig::default()
    });
    let mut video = MaterialVideo::new(format!("{name}-file"));
    video.kind = "video".to_owned();
    video.has_audio = true;
    inside.materials.videos.push(video);
    let mut row = Track::main(name);
    for (index, (start, length)) in spans.iter().enumerate() {
        let span = TimeRange::new(*start, *length);
        row.segments.push(Segment::new(
            format!("{name}-colour-{index}"),
            color,
            span.clone(),
        ));
        // It has no path, so it draws nothing and only sounds.
        let mut sound = Segment::new(
            format!("{name}-{index}"),
            format!("{name}-file"),
            span.clone(),
        );
        sound.source_range = Some(TimeRange::new(0, *length));
        row.segments.push(sound);
    }
    inside.tracks.push(row);
}

fn angle(id: &str, row: &str) -> Angle {
    Angle {
        id: id.to_owned(),
        track: row.into(),
        ..Angle::default()
    }
}

/// Four seconds of a red, a green and a blue camera and a recorder. The
/// blue camera stopped from 1 s to 3 s.
fn inside() -> Draft {
    let mut inside = Draft::empty("inside");
    inside.canvas_config.width = 2;
    inside.canvas_config.height = 2;
    inside.tracks.clear();
    camera(&mut inside, "red", "0xFFFF0000", &[(0, 4 * SECOND)]);
    camera(&mut inside, "green", "0xFF00FF00", &[(0, 4 * SECOND)]);
    camera(
        &mut inside,
        "blue",
        "0xFF0000FF",
        &[(0, SECOND), (3 * SECOND, SECOND)],
    );
    inside.materials.audios.push(MaterialAudio {
        id: "tape-file".into(),
        ..MaterialAudio::default()
    });
    let mut row = Track::main("tape");
    row.kind = TrackType::Audio;
    row.segments.push(Segment::new(
        "tape-0",
        "tape-file",
        TimeRange::new(0, 4 * SECOND),
    ));
    inside.tracks.push(row);
    inside.duration = Micros(4 * SECOND);
    inside
}

/// One cut of the clip: where it is on the timeline, the inside time it
/// starts at, and its angle.
type Cut<'a> = (i64, i64, i64, &'a str);

fn multicam(cuts: &[Cut<'_>]) -> Draft {
    let mut draft = Draft::empty("outer");
    draft.canvas_config.width = 2;
    draft.canvas_config.height = 2;
    let mut material = MaterialDraft::compound("cams".into(), "Interview", inside());
    material.multicam = Some(Multicam {
        angles: vec![
            angle("a-red", "red"),
            angle("a-green", "green"),
            angle("a-blue", "blue"),
            angle("a-tape", "tape"),
        ],
        ..Multicam::default()
    });
    draft.materials.drafts.push(material);
    for (index, (start, length, from, shows)) in cuts.iter().enumerate() {
        let mut segment = Segment::new(
            format!("cut-{index}"),
            "cams",
            TimeRange::new(*start, *length),
        );
        segment.source_range = Some(TimeRange::new(*from, *length));
        segment.angle = (!shows.is_empty()).then(|| (*shows).to_owned());
        draft.tracks[0].segments.push(segment);
    }
    draft
}

fn choice(draft: &mut Draft) -> &mut Multicam {
    draft.materials.drafts[0].multicam.as_mut().unwrap()
}

fn picture_with(draft: &Draft, time: i64, clips: &mut OpenClips, revision: u64) -> [u8; 4] {
    let rgba = frame(
        &Snapshot::new(draft),
        Micros(time),
        &mut SoftwareDevice::new(),
        &ReaderFactory::new(),
        clips,
        revision,
    )
    .expect("frame")
    .rgba;
    let first: [u8; 4] = rgba[..4].try_into().unwrap();
    assert!(rgba.chunks(4).all(|pixel| pixel == first), "not one colour");
    first
}

fn picture(draft: &Draft, time: i64) -> [u8; 4] {
    picture_with(draft, time, &mut OpenClips::new(), 0)
}

/// The clips the mix asks for at `time`, and when.
fn asked(draft: &Draft, time: i64) -> Vec<(String, i64)> {
    let mut asked = Vec::new();
    for clock in [ClockKind::Export, ClockKind::Playback] {
        let mut now = Vec::new();
        audio_slice(
            &Snapshot::new(draft),
            Micros(time),
            MixWindow {
                rate: 1_000,
                limiter: 0,
                frames: 4,
            },
            clock,
            |segment, when, count, rate| {
                now.push((segment.to_string(), when.0));
                Ok(ClipPcm::Ready(
                    Pcm::from_f32(rate, ChannelLayout::mono(), vec![0.5; count as usize]).unwrap(),
                ))
            },
        )
        .expect("mix");
        if clock == ClockKind::Playback {
            assert_eq!(now, asked, "playback and export hear the same");
        }
        asked = now;
    }
    asked
}

fn heard(draft: &Draft, time: i64) -> Vec<String> {
    asked(draft, time).into_iter().map(|(id, _)| id).collect()
}

fn three() -> Draft {
    multicam(&[
        (0, SECOND, 0, "a-red"),
        (SECOND, SECOND, SECOND, "a-green"),
        (2 * SECOND, 2 * SECOND, 2 * SECOND, "a-blue"),
    ])
}

#[test]
fn each_cut_draws_its_own_angle() {
    let draft = three();
    let before = draft.clone();
    assert_eq!(picture(&draft, 0), RED);
    assert_eq!(picture(&draft, SECOND - 1), RED);
    assert_eq!(picture(&draft, SECOND), GREEN);
    // Where the angle's camera was stopped nothing is drawn, and no other
    // angle stands in for it.
    assert_eq!(picture(&draft, 2 * SECOND), NOTHING);
    assert_eq!(picture(&draft, 3 * SECOND), BLUE);
    assert_eq!(draft, before);
}

#[test]
fn a_cut_whose_angle_is_missing_shows_the_first_with_a_picture() {
    for shows in ["", "nowhere", "a-tape"] {
        assert_eq!(picture(&multicam(&[(0, SECOND, 0, shows)]), 0), RED);
    }
    // The angle's row was taken out of the inside.
    let mut draft = three();
    draft.materials.drafts[0]
        .draft
        .as_mut()
        .unwrap()
        .tracks
        .remove(1);
    assert_eq!(picture(&draft, SECOND), RED);
}

#[test]
fn one_angle_is_heard_all_through_whichever_is_shown() {
    let mut draft = three();
    // Unset: the first with sound.
    for time in [0, SECOND, 2 * SECOND] {
        assert_eq!(heard(&draft, time), ["red-0"], "at {time}");
    }
    // The recorder, under every camera and where the blue one was stopped.
    choice(&mut draft).sound = Some("a-tape".to_owned());
    for time in [0, SECOND, 2 * SECOND, 3 * SECOND] {
        assert_eq!(asked(&draft, time), [("tape-0".to_owned(), time)]);
    }
    // A camera heard and not shown.
    choice(&mut draft).sound = Some("a-green".to_owned());
    assert_eq!(picture(&draft, 0), RED);
    assert_eq!(heard(&draft, 0), ["green-0"]);
}

#[test]
fn with_follow_each_cut_sounds_the_angle_it_shows() {
    let mut draft = three();
    choice(&mut draft).follow = true;
    choice(&mut draft).sound = Some("a-tape".to_owned());
    assert_eq!(heard(&draft, 0), ["red-0"]);
    assert_eq!(heard(&draft, SECOND), ["green-0"]);
    assert!(heard(&draft, 2 * SECOND).is_empty(), "a stopped camera");
    assert_eq!(heard(&draft, 3 * SECOND), ["blue-1"]);
}

#[test]
fn a_row_no_angle_names_plays_over_every_angle() {
    let mut draft = three();
    choice(&mut draft).angles.remove(2);
    choice(&mut draft).sound = Some("a-green".to_owned());
    // The blue row is no angle's now: over both others while it plays, and
    // heard beside the kept sound.
    assert_eq!(heard(&draft, 0), ["green-0", "blue-0"]);
    assert_eq!(heard(&draft, SECOND), ["green-0"]);
}

#[test]
fn the_picture_follows_a_change_of_angle_with_the_files_still_open() {
    let mut draft = three();
    let mut clips = OpenClips::new();
    assert_eq!(picture_with(&draft, 0, &mut clips, 1), RED);
    draft.tracks[0].segments[0].angle = Some("a-green".to_owned());
    assert_eq!(picture_with(&draft, 0, &mut clips, 2), GREEN);
}

#[test]
fn a_transition_mixes_the_two_angles() {
    let mut draft = three();
    draft.materials.transitions.push(MaterialTransition {
        id: "blend".into(),
        effect_id: "cutlass-dissolve".to_owned(),
        duration: Micros(200_000),
        is_overlap: true,
        ..MaterialTransition::default()
    });
    draft.tracks[0].segments[0]
        .extra_material_refs
        .push("blend".into());
    assert_eq!(picture(&draft, SECOND - 100_001), RED);
    assert_eq!(picture(&draft, SECOND), [128, 128, 0, 255]);
    assert_eq!(picture(&draft, SECOND + 100_000), GREEN);
    // The same two on the GPU, on either side of the cut.
    for time in [SECOND - 50_000, SECOND + 50_000] {
        let layers = crate::frame::layers_in(
            &Snapshot::new(&draft),
            Micros(time),
            &mut SoftwareDevice::new(),
            &ReaderFactory::new(),
            &mut OpenClips::new(),
            0,
            None,
        )
        .expect("layers");
        let sides = layers.layers.iter().find_map(|layer| match &layer.source {
            crate::GpuSource::Transition {
                outgoing, incoming, ..
            } => Some((flat(outgoing), flat(incoming))),
            _ => None,
        });
        assert_eq!(sides, Some((RED, GREEN)), "at {time}");
    }
}

/// The one colour of a transition's side.
fn flat(side: &crate::FrameLayers) -> [u8; 4] {
    side.layers
        .iter()
        .find_map(|layer| match &layer.source {
            crate::GpuSource::Rgba(picture) => Some(picture.rgba()[..4].try_into().unwrap()),
            crate::GpuSource::Nested(child) => Some(flat(child)),
            _ => None,
        })
        .expect("a colour")
}

#[test]
fn speed_and_reverse_keep_the_angle_and_its_time() {
    // The blue camera at twice the speed: four seconds of it in two.
    let mut draft = multicam(&[(0, 2 * SECOND, 0, "a-blue")]);
    choice(&mut draft).sound = Some("a-green".to_owned());
    let cut = &mut draft.tracks[0].segments[0];
    cut.speed = 2.0;
    cut.source_range = Some(TimeRange::new(0, 4 * SECOND));
    assert_eq!(picture(&draft, 400_000), BLUE);
    assert_eq!(picture(&draft, SECOND), NOTHING);
    assert_eq!(picture(&draft, 1_600_000), BLUE);
    assert_eq!(
        asked(&draft, SECOND),
        [("green-0".to_owned(), 2 * SECOND)],
        "the kept sound at the same place inside"
    );

    // Backward from 3.5 s to 0.5 s.
    let mut draft = multicam(&[(0, 3 * SECOND, 500_000, "a-blue")]);
    draft.tracks[0].segments[0].reverse = true;
    choice(&mut draft).follow = true;
    assert_eq!(picture(&draft, 100_000), BLUE);
    assert_eq!(picture(&draft, SECOND), NOTHING);
    assert_eq!(picture(&draft, 2_900_000), BLUE);
    assert_eq!(heard(&draft, 100_000), ["blue-1"]);
    assert!(heard(&draft, SECOND).is_empty());
    assert_eq!(heard(&draft, 2_900_000), ["blue-0"]);
}

#[test]
fn a_multi_camera_clip_inside_a_compound_or_frameless_plays_its_angles() {
    let mut inner = three();
    choice(&mut inner).sound = Some("a-tape".to_owned());
    for depth in 1..=2 {
        inner = {
            let mut outer = Draft::empty(format!("outer-{depth}"));
            outer.canvas_config = inner.canvas_config.clone();
            outer.materials.drafts.push(MaterialDraft::compound(
                "group".into(),
                "Compound clip",
                inner,
            ));
            let mut group = Segment::new(
                format!("group-{depth}"),
                "group",
                TimeRange::new(0, 4 * SECOND),
            );
            group.source_range = Some(TimeRange::new(0, 4 * SECOND));
            outer.tracks[0].segments.push(group);
            outer
        };
        assert_eq!(picture(&inner, 0), RED);
        assert_eq!(picture(&inner, SECOND), GREEN);
        assert_eq!(picture(&inner, 3 * SECOND), BLUE);
        assert_eq!(heard(&inner, SECOND), ["tape-0"]);
        let clips = nested_clips(&inner, None);
        assert_eq!(
            clips
                .iter()
                .filter(|clip| clip.heard && clip.segment.id.as_str() == "tape-0")
                .count(),
            3,
            "once for each cut"
        );
    }
    let mut frameless = three();
    for cut in &mut frameless.tracks[0].segments {
        cut.frameless = true;
    }
    assert_eq!(picture(&frameless, 0), RED);
    assert_eq!(picture(&frameless, SECOND), GREEN);
}

#[test]
fn the_clips_listed_are_those_the_shown_and_heard_angles_play() {
    let mut draft = three();
    choice(&mut draft).sound = Some("a-green".to_owned());
    let listed = |range: TimeRange| -> (Vec<String>, Vec<String>) {
        let clips = nested_clips(&draft, Some(&range));
        // The other angles' are there too, for a job that looks ahead.
        assert!(clips.len() >= 9);
        let ids = |keep: &dyn Fn(&crate::NestedClip<'_>) -> bool| {
            clips
                .iter()
                .filter(|clip| keep(clip))
                .map(|clip| clip.segment.id.to_string())
                .collect()
        };
        (ids(&|clip| clip.drawn), ids(&|clip| clip.heard))
    };
    let (drawn, heard) = listed(TimeRange::new(0, SECOND));
    assert_eq!(drawn, ["red-colour-0", "red-0"]);
    assert_eq!(heard, ["green-0"]);
    let (drawn, _) = listed(TimeRange::new(SECOND, SECOND));
    assert_eq!(drawn, ["green-colour-0", "green-0"]);
}

#[test]
fn an_effect_on_an_angle_not_shown_is_not_named_as_left_out() {
    let mut draft = three();
    let inside = draft.materials.drafts[0].draft.as_mut().unwrap();
    let mut row = Track::main("effects");
    row.kind = TrackType::Effect;
    for (id, bound) in [("on-green", Some("green-0")), ("over-all", None)] {
        inside.materials.video_effects.push(MaterialVideoEffect {
            id: id.into(),
            effect_id: "recipe/vignette".to_owned(),
            ..MaterialVideoEffect::default()
        });
        let mut effect = Segment::new(id, id, TimeRange::new(0, 4 * SECOND));
        effect.bind_to(bound.map(Into::into).as_ref());
        row.segments.push(effect);
    }
    inside.tracks.push(row);
    let named = |start: i64| -> Vec<String> {
        recipe_effect_clips(&draft, &TimeRange::new(start, SECOND))
            .iter()
            .map(ToString::to_string)
            .collect()
    };
    assert_eq!(named(0), ["over-all"]);
    assert_eq!(named(SECOND), ["on-green", "over-all"]);
}

#[test]
fn a_cameras_sound_taken_off_it_is_heard_once() {
    // The green camera's own sound was separated onto a row no angle names.
    let mut draft = three();
    choice(&mut draft).sound = Some("a-green".to_owned());
    let inside = draft.materials.drafts[0].draft.as_mut().unwrap();
    inside.materials.audios.push(MaterialAudio {
        id: "taken".into(),
        kind: "video_original_sound".to_owned(),
        video_id: "green-file".into(),
        ..MaterialAudio::default()
    });
    let mut row = Track::main("taken-row");
    row.kind = TrackType::Audio;
    row.segments.push(Segment::new(
        "taken-0",
        "taken",
        TimeRange::new(0, 4 * SECOND),
    ));
    inside.tracks.push(row);
    inside.relationships.push(cutlass_model::Relationship {
        kind: "linkage".to_owned(),
        id_to_id: vec![LinkPair {
            owner: "green-0".into(),
            dependent: "taken-0".into(),
        }],
        ..cutlass_model::Relationship::default()
    });
    assert_eq!(heard(&draft, 0), ["taken-0"]);
}

/// `draft`'s first two seconds at 48 kHz in windows of `frames`. The kept
/// sound's sample `k` is `k`, as a reader finds it: the nearest to the time
/// asked for.
fn counted(draft: &Draft, frames: u32) -> Vec<f32> {
    let window = MixWindow {
        rate: 48_000,
        limiter: 0,
        frames,
    };
    let mut heard = Vec::new();
    while heard.len() < 96_000 {
        let time = i64::try_from(heard.len()).unwrap() * SECOND / 48_000;
        let mixed = audio_slice(
            &Snapshot::new(draft),
            Micros(time),
            window,
            ClockKind::Export,
            |_, when, count, rate| {
                let first = (when.0 * i64::from(rate) + SECOND / 2) / SECOND;
                #[allow(clippy::cast_precision_loss)]
                let samples = (first..first + i64::from(count))
                    .map(|sample| sample as f32)
                    .collect();
                Ok(ClipPcm::Ready(
                    Pcm::from_f32(rate, ChannelLayout::mono(), samples).unwrap(),
                ))
            },
        )
        .expect("mix");
        assert_eq!(mixed.pcm.samples, frames, "a hole at {time}");
        heard.extend_from_slice(mixed.pcm.as_f32().unwrap());
    }
    heard
}

#[test]
fn touching_cuts_sound_as_the_uncut_clip() {
    let whole = multicam(&[(0, 4 * SECOND, 0, "a-red")]);
    // Between two samples, so each side's first sample is a rounded time.
    let at = 1_234_567;
    let next = 1_301_009;
    let cut = multicam(&[
        (0, at, 0, "a-red"),
        (at, next - at, at, "a-blue"),
        (next, 4 * SECOND - next, next, "a-green"),
    ]);
    for frames in [480, 1_024, 1_601] {
        let (whole, cut) = (counted(&whole, frames), counted(&cut, frames));
        assert_eq!(whole.len(), cut.len());
        for (index, (whole, cut)) in whole.iter().zip(&cut).enumerate() {
            assert!(
                (whole - cut).abs() <= 1.0,
                "sample {index} in windows of {frames}: {whole} and {cut}"
            );
        }
        for (index, pair) in cut.windows(2).enumerate() {
            let step = pair[1] - pair[0];
            assert!((0.0..=2.0).contains(&step), "a jump of {step} at {index}");
        }
    }
}

#[test]
fn a_request_that_sets_an_angle_changes_the_revision_and_the_picture() {
    use cutlass_session::{AngleCut, Request, Session};
    let mut session = Session::open(multicam(&[(0, 4 * SECOND, 0, "a-red")]));
    let mut clips = OpenClips::new();
    let first = session.revision();
    assert_eq!(
        picture_with(session.draft(), SECOND, &mut clips, first),
        RED
    );
    let set = Request::SetAngle {
        segment_id: "cut-0".into(),
        angle: "a-green".to_owned(),
    };
    let second = session.apply(first, &[set]).unwrap();
    assert_ne!(second, first);
    assert_eq!(
        picture_with(session.draft(), SECOND, &mut clips, second),
        GREEN
    );
    let cut = |at, angle: &str| AngleCut {
        at: Micros(at),
        angle: angle.to_owned(),
        segment_id: "".into(),
    };
    let list = Request::CutAngles {
        segment_id: "cut-0".into(),
        cuts: vec![cut(0, "a-red"), cut(2 * SECOND, "a-green")],
        replace: true,
    };
    let third = session.apply(second, &[list]).unwrap();
    let mut at = |time| picture_with(session.draft(), time, &mut clips, third);
    assert_eq!([at(SECOND), at(3 * SECOND)], [RED, GREEN]);
    let fourth = session.undo().unwrap();
    assert_ne!(fourth, third);
    assert_eq!(
        picture_with(session.draft(), SECOND, &mut clips, fourth),
        GREEN
    );
}

type Spoil = (&'static str, fn(&mut Draft));

/// What a project file made by hand, or by something gone wrong, can hold.
const SPOILED: &[Spoil] = &[
    ("no angles", |draft| choice(draft).angles.clear()),
    ("no rows", |draft| within(draft).tracks.clear()),
    ("no inside", |draft| draft.materials.drafts[0].draft = None),
    ("rows that are not there", |draft| {
        for angle in &mut choice(draft).angles {
            angle.track = "gone".into();
        }
    }),
    ("angles alike", |draft| {
        for angle in &mut choice(draft).angles {
            angle.id = "a-red".to_owned();
            angle.track = "red".into();
        }
    }),
    ("angles with no id", |draft| {
        for angle in &mut choice(draft).angles {
            angle.id.clear();
        }
    }),
    ("a sound that is not there", |draft| {
        choice(draft).sound = Some("gone".to_owned());
    }),
    ("clips past the end of time", |draft| {
        for clip in within(draft)
            .tracks
            .iter_mut()
            .flat_map(|row| &mut row.segments)
        {
            clip.target = TimeRange::new(i64::MAX - 5, i64::MAX);
        }
    }),
    ("clips before the start of time", |draft| {
        for clip in within(draft)
            .tracks
            .iter_mut()
            .flat_map(|row| &mut row.segments)
        {
            clip.target = TimeRange::new(i64::MIN, i64::MAX);
            clip.source_range = Some(TimeRange::new(i64::MIN, i64::MAX));
        }
    }),
    ("clips that last less than nothing", |draft| {
        for clip in within(draft)
            .tracks
            .iter_mut()
            .flat_map(|row| &mut row.segments)
        {
            clip.target.duration = Micros(-SECOND);
        }
    }),
    ("cuts that play from the end of time", |draft| {
        for cut in &mut draft.tracks[0].segments {
            cut.source_range = Some(TimeRange::new(i64::MAX - 5, i64::MAX));
        }
    }),
    ("cuts that play from before it", |draft| {
        for cut in &mut draft.tracks[0].segments {
            cut.source_range = Some(TimeRange::new(i64::MIN, i64::MAX));
        }
    }),
    ("cuts that play nothing", |draft| {
        for cut in &mut draft.tracks[0].segments {
            cut.source_range = Some(TimeRange::new(0, 0));
        }
    }),
    ("a last cut without end", |draft| {
        let last = draft.tracks[0].segments.last_mut().unwrap();
        last.target.duration = Micros(i64::MAX);
        last.source_range = None;
    }),
    ("cuts out of order", |draft| {
        draft.tracks[0].segments.reverse()
    }),
    ("speeds that are none", |draft| {
        for (cut, speed) in draft.tracks[0]
            .segments
            .iter_mut()
            .zip([0.0, f64::NAN, -1.0])
        {
            cut.speed = speed;
        }
    }),
    ("a clip inside itself", |draft| {
        let material = draft.materials.drafts[0].clone();
        within(draft).materials.drafts.push(material);
        let mut nested = Segment::new("nested", "cams", TimeRange::new(0, 4 * SECOND));
        nested.angle = Some("a-red".to_owned());
        within(draft).tracks[0].segments = vec![nested];
    }),
];

fn within(draft: &mut Draft) -> &mut Draft {
    draft.materials.drafts[0].draft.as_mut().unwrap()
}

/// Draw, mix and list `draft`, whatever comes of it.
fn play(draft: &Draft) {
    let range = TimeRange::new(0, 4 * SECOND);
    let _ = nested_clips(draft, Some(&range));
    let _ = recipe_effect_clips(draft, &range);
    for time in [0, SECOND, 3 * SECOND, i64::MAX - 1] {
        let _ = frame(
            &Snapshot::new(draft),
            Micros(time),
            &mut SoftwareDevice::new(),
            &ReaderFactory::new(),
            &mut OpenClips::new(),
            0,
        );
        for clock in [ClockKind::Export, ClockKind::Playback] {
            let window = MixWindow {
                rate: 1_000,
                limiter: 0,
                frames: 4,
            };
            let _ = audio_slice(
                &Snapshot::new(draft),
                Micros(time),
                window,
                clock,
                |_, _, count, rate| {
                    let quiet = vec![0.0; count as usize];
                    Ok(ClipPcm::Ready(
                        Pcm::from_f32(rate, ChannelLayout::mono(), quiet).unwrap(),
                    ))
                },
            );
        }
    }
}

/// A project that holds impossible values is played and edited, or refused,
/// and never brings the app down.
#[test]
fn a_spoiled_project_is_played_and_edited_without_a_crash() {
    use cutlass_session::{AngleCut, Request, Session};
    let clip = || "cut-1".into();
    let requests = [
        Request::SetAngle {
            segment_id: clip(),
            angle: "a-blue".to_owned(),
        },
        Request::SwitchAngle {
            segment_id: clip(),
            at: Micros(SECOND + SECOND / 2),
            angle: "a-red".to_owned(),
            right_id: "right".into(),
        },
        Request::CutAngles {
            segment_id: clip(),
            cuts: vec![AngleCut {
                at: Micros(SECOND + SECOND / 2),
                angle: "a-red".to_owned(),
                segment_id: "right".into(),
            }],
            replace: true,
        },
        Request::SetMulticamSound {
            segment_id: clip(),
            angle: Some("a-red".to_owned()),
            follow: false,
        },
        Request::SlideAngle {
            segment_id: clip(),
            angle: "a-red".to_owned(),
            by: Micros(-SECOND),
        },
        Request::SlideAngle {
            segment_id: clip(),
            angle: "a-red".to_owned(),
            by: Micros(i64::MAX),
        },
        Request::RenameAngle {
            segment_id: clip(),
            angle: "a-red".to_owned(),
            name: "Red".to_owned(),
        },
        Request::RollCut {
            left_id: "cut-0".into(),
            right_id: clip(),
            at: Micros(SECOND / 2),
        },
        Request::FlattenMulticam {
            segment_id: clip(),
            sound_track_id: "kept".into(),
            prefix: "flat".to_owned(),
        },
        Request::Ungroup { segment_id: clip() },
        Request::SetConstantSpeed {
            segment_id: clip(),
            speed: 2.0,
        },
        Request::SetReverse {
            segment_id: clip(),
            reverse: true,
            path: String::new(),
        },
    ];
    for (what, spoil) in SPOILED {
        let mut draft = three();
        spoil(&mut draft);
        println!("{what}");
        play(&draft);
        for request in &requests {
            println!("  {request:?}");
            let mut session = Session::open(draft.clone());
            let _ = session.apply(session.revision(), std::slice::from_ref(request));
            let _ = crate::sounds_same(&draft, session.draft());
            play(session.draft());
        }
    }
}

#[test]
fn the_sound_is_mixed_from_the_inside_as_it_is_stored() {
    let draft = multicam(&[(0, 4 * SECOND, 0, "a-green")]);
    let stored = draft.materials.drafts[0].draft.as_deref().unwrap();
    let mut asked = 0;
    let window = MixWindow {
        rate: 1_000,
        limiter: 0,
        frames: 20,
    };
    audio_slice(
        &Snapshot::new(&draft),
        Micros(0),
        window,
        ClockKind::Export,
        |id, _, _, _| {
            asked += 1;
            let clips = stored.tracks.iter().flat_map(|row| &row.segments);
            let mut ids = clips.map(|segment| &segment.id);
            assert!(ids.any(|own| std::ptr::eq(own, id)), "{id} is of a copy");
            Ok(ClipPcm::Missing)
        },
    )
    .unwrap_err();
    assert_eq!(asked, 1);
}

#[test]
fn the_inside_is_copied_once_a_revision_for_each_angle_and_follows_an_edit() {
    let draft = multicam(&[(0, SECOND, 0, "a-green"), (SECOND, SECOND, SECOND, "a-red")]);
    let mut clips = OpenClips::new();
    let copy = |clips: &mut OpenClips, draft: &Draft, cut: usize| {
        let material = &draft.materials.drafts[0];
        let inside = clips.played(material, &draft.tracks[0].segments[cut]);
        std::ptr::from_ref::<Draft>(&inside.unwrap()).addr()
    };
    assert_eq!(picture_with(&draft, 0, &mut clips, 1), GREEN);
    let green = copy(&mut clips, &draft, 0);
    for step in 0..5 {
        let time = step * SECOND / 3;
        let shown = if time < SECOND { GREEN } else { RED };
        assert_eq!(picture_with(&draft, time, &mut clips, 1), shown);
        assert_eq!(copy(&mut clips, &draft, 0), green, "copied again");
    }
    assert_ne!(copy(&mut clips, &draft, 1), green);

    // An edit inside is drawn at the next revision.
    let mut changed = draft.clone();
    let inside = changed.materials.drafts[0].draft.as_mut().unwrap();
    inside.tracks[1].segments[0].material_id = "0xFF0000FF".into();
    assert_eq!(picture_with(&changed, 0, &mut clips, 2), BLUE);
}
