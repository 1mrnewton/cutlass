use std::fs::{self, File};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use cutlass_container::{Demux, Input, OpenError, Probe, ProbeResult};
use cutlass_engine::ReaderFactory;
use cutlass_model::{Algorithm, MaterialVideo, TrackType, VideoAlgorithm};
use cutlass_motion::Subject;
use cutlass_renderer_software::SoftwareDevice;
use cutlass_still::{StillDemux, StillProbe, still_limits};
use cutlass_store::{SubjectPath, save_subject_path};

use super::*;
use crate::{FrameLayers, OpenClips, Snapshot, frame_in, layers_in};

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "cutlass-eval-reframe-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../engine/fixtures")
        .join(name)
}

fn open_still(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
    let file = File::open(path).map_err(|error| OpenError::Source {
        message: error.to_string(),
    })?;
    let len = file
        .metadata()
        .map_err(|error| OpenError::Source {
            message: error.to_string(),
        })?
        .len();
    Ok(Box::new(StillDemux::open(Input::random(
        file,
        len,
        still_limits(),
    ))?))
}

fn stills() -> ReaderFactory {
    let mut factory = ReaderFactory::new();
    factory.register_container(
        |header: &[u8]| -> ProbeResult { StillProbe.probe(header) },
        open_still,
    );
    cutlass_png::register_decoders(factory.decoders_mut());
    cutlass_jpeg::register_decoders(factory.decoders_mut());
    factory
}

/// A project holding `pattern.png` as `walk.png`, and a draft whose one
/// clip shows a second of it from 1 s on a 16 by 16 canvas, cut to `ratio`
/// when there is one.
fn project(ratio: Option<&str>) -> (Temp, Draft) {
    let temp = Temp::new();
    fs::copy(fixture("pattern.png"), temp.0.join("walk.png")).unwrap();
    let mut draft = Draft::empty("D");
    draft.fps = 10.0;
    draft.canvas_config.width = 16;
    draft.canvas_config.height = 16;
    draft.materials.videos.push(MaterialVideo {
        id: "m".into(),
        kind: "video".into(),
        path: "walk.png".into(),
        width: 16,
        height: 16,
        duration: Micros(5_000_000),
        video_algorithm: ratio.map(|ratio| VideoAlgorithm {
            algorithms: vec![Algorithm {
                kind: Algorithm::AUTO_REFRAME.into(),
                level: 1,
                ratio: ratio.into(),
                ..Algorithm::default()
            }],
            ..VideoAlgorithm::default()
        }),
        ..MaterialVideo::default()
    });
    let mut segment = Segment::new("v", "m", TimeRange::new(2_000_000, 1_000_000));
    segment.source_range = Some(TimeRange::new(1_000_000, 1_000_000));
    draft.tracks[0].segments.push(segment);
    (temp, draft)
}

fn draw(draft: &Draft, root: &Path, at: i64) -> Vec<u8> {
    let mut clips = OpenClips::new();
    frame_in(
        &Snapshot::new(draft),
        Micros(at),
        &mut SoftwareDevice::new(),
        &stills(),
        &mut clips,
        0,
        Some(root),
    )
    .unwrap()
    .rgba
}

/// Keeps a track with the subject at `x` across in every sample, as the
/// job would.
fn keep_track(temp: &Temp, draft: &Draft, x: f64) {
    let ask = reframe_ask(draft, Some(&temp.0), &"v".into()).unwrap();
    let samples = (ask.range.duration.0 as f64 * ask.rate / 1e6).ceil() as usize;
    let path = SubjectPath {
        width: 16,
        height: 16,
        subjects: vec![
            Subject {
                x,
                y: 0.5,
                weight: 1.0
            };
            samples
        ],
    };
    save_subject_path(&temp.0, &ask.key(), &path).unwrap();
}

#[test]
fn the_ask_is_the_whole_file_at_the_sample_rate() {
    let (temp, draft) = project(None);
    let ask = reframe_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    assert_eq!(ask.source, temp.0.join("walk.png").canonicalize().unwrap());
    assert_eq!(ask.range, TimeRange::new(0, 5_000_000));
    assert_eq!(ask.rate, REFRAME_RATE);
    assert_eq!(ask.key().model, REFRAME_MODEL);
    assert_eq!(ask.frames().range, ask.range);
    let mut text = draft.clone();
    text.tracks[0].kind = TrackType::Text;
    let Err(EnhanceError::Clip { reason }) = reframe_ask(&text, Some(&temp.0), &"v".into()) else {
        panic!("a graphic was reframed");
    };
    assert!(reason.contains("reframed"), "{reason}");
    let mut escaping = draft;
    escaping.materials.videos[0].path = "../../etc/passwd".into();
    assert!(reframe_ask(&escaping, Some(&temp.0), &"v".into()).is_err());
}

#[test]
fn a_reframed_clip_is_cut_around_its_subject_once_there_is_a_track() {
    let (temp, draft) = project(Some("9:16"));
    let (_, plain) = project(None);
    let own = draw(&plain, &temp.0, 2_500_000);
    let segment = draft.tracks[0].segments[0].clone();
    let mut clips = OpenClips::new();
    clips.set_project(Some(&temp.0));
    assert_eq!(
        crop_at(&mut clips, &draft, &segment, Micros(2_500_000), (16, 16)),
        None,
        "no track yet"
    );
    assert_eq!(draw(&draft, &temp.0, 2_500_000), own);
    keep_track(&temp, &draft, 0.95);
    let mut clips = OpenClips::new();
    clips.set_project(Some(&temp.0));
    let crop = crop_at(&mut clips, &draft, &segment, Micros(2_500_000), (16, 16)).unwrap();
    // A 9:16 window in a square frame: full height, as far right as it goes.
    assert!((crop.upper_right_x - 1.0).abs() < 1e-6, "{crop:?}");
    assert!(
        (crop.upper_left_x - (1.0 - 9.0 / 16.0)).abs() < 1e-6,
        "{crop:?}"
    );
    assert_eq!((crop.upper_left_y, crop.lower_left_y), (0.0, 1.0));
    assert_ne!(draw(&draft, &temp.0, 2_500_000), own);
    // No project folder, or off, keeps the clip's own crop.
    let mut loose = OpenClips::new();
    assert_eq!(
        crop_at(&mut loose, &draft, &segment, Micros(2_500_000), (16, 16)),
        None
    );
    assert_eq!(
        crop_at(
            &mut clips,
            &plain,
            &plain.tracks[0].segments[0],
            Micros(2_500_000),
            (16, 16)
        ),
        None
    );
}

#[test]
fn another_shape_is_planned_again_from_the_same_track() {
    let (temp, draft) = project(Some("9:16"));
    keep_track(&temp, &draft, 0.05);
    let segment = draft.tracks[0].segments[0].clone();
    let mut clips = OpenClips::new();
    clips.set_project(Some(&temp.0));
    let tall = crop_at(&mut clips, &draft, &segment, Micros(2_200_000), (16, 16)).unwrap();
    assert!(tall.upper_left_x.abs() < 1e-6, "{tall:?}");
    let mut wide = draft.clone();
    wide.materials.videos[0]
        .video_algorithm
        .as_mut()
        .unwrap()
        .algorithms[0]
        .ratio = "16:9".into();
    let cut = crop_at(&mut clips, &wide, &segment, Micros(2_200_000), (16, 16)).unwrap();
    assert_eq!((cut.upper_left_x, cut.upper_right_x), (0.0, 1.0));
    assert!(
        (cut.lower_left_y - cut.upper_left_y - 9.0 / 16.0).abs() < 1e-6,
        "{cut:?}"
    );
    let square = crop_at(&mut clips, &wide, &segment, Micros(2_200_000), (16, 9));
    assert!(square.is_some(), "the canvas is part of what is planned");
}

#[test]
fn a_window_between_samples_lies_between_them() {
    let reframed = Reframed {
        ask: ReframeAsk {
            source: "a".into(),
            range: TimeRange::new(1_000_000, 1_000_000),
            rate: 5.0,
        },
        reframe: Reframe {
            ratio: "9:16".into(),
            stability: 2,
            speed: 2,
        },
        canvas: (16, 16),
        size: (0.5, 1.0),
        middles: vec![(0.3, 0.5), (0.5, 0.5)],
    };
    assert_eq!(reframed.at(Micros(1_100_000)), Some((0.4, 0.5)));
    assert_eq!(reframed.at(Micros(0)), Some((0.3, 0.5)));
    assert_eq!(reframed.at(Micros(9_000_000)), Some((0.5, 0.5)));
    let empty = Reframed {
        middles: Vec::new(),
        ..reframed
    };
    assert_eq!(empty.at(Micros(1_000_000)), None);
}

/// Lists `work` on clip `clip`.
fn own_work(draft: &mut Draft, clip: usize, work: cutlass_model::RawMaterial) {
    let segment = &mut draft.tracks[0].segments[clip];
    segment.extra_material_refs.push(work.id.clone());
    draft.materials.common_mask.push(work);
}

/// A circle mask, off the middle, on clip `clip`.
fn circled(draft: &mut Draft, clip: usize) {
    let mut circle = cutlass_effects::Mask::new(cutlass_effects::MaskShape::Circle);
    circle.x = 0.3;
    circle.width = 0.6;
    circle.height = 0.6;
    let mask = cutlass_model::RawMaterial {
        id: format!("mask-{clip}").as_str().into(),
        kind: cutlass_effects::MASK.to_owned(),
        fields: circle.to_fields(),
    };
    own_work(draft, clip, mask);
}

fn gpu(draft: &Draft, root: &Path, at: i64) -> FrameLayers {
    layers_in(
        &Snapshot::new(draft),
        Micros(at),
        &mut SoftwareDevice::new(),
        &stills(),
        &mut OpenClips::new(),
        0,
        Some(root),
    )
    .unwrap()
}

/// `draft` with Auto reframe off and each clip cropped by hand to the
/// window it had at its time of `at`.
fn cropped_by_hand(draft: &Draft, root: &Path, at: &[i64]) -> Draft {
    let mut clips = OpenClips::new();
    clips.set_project(Some(root));
    let mut hand = draft.clone();
    for (place, at) in at.iter().enumerate() {
        let segment = &draft.tracks[0].segments[place];
        let crop = crop_at(&mut clips, draft, segment, Micros(*at), (16, 16)).unwrap();
        let id = format!("hand-{place}");
        let mut video = draft.materials.videos[0].clone();
        video.id = id.as_str().into();
        video.crop = crop;
        video.video_algorithm = None;
        hand.materials.videos.push(video);
        hand.tracks[0].segments[place].material_id = id.as_str().into();
    }
    hand
}

#[test]
fn masks_and_cut_outs_sit_on_the_window_a_reframed_clip_is_drawn_through() {
    let (temp, plain) = project(Some("9:16"));
    keep_track(&temp, &plain, 0.95);
    let at = 2_500_000;
    // The right half of the whole frame, as a selection is stored.
    let half = cutlass_effects::Selection::from_alpha(2, 1, &[0, 255], Micros(0)).unwrap();
    let mut masked = plain.clone();
    circled(&mut masked, 0);
    let mut picked = plain.clone();
    let object = cutlass_model::RawMaterial {
        id: "object".into(),
        kind: cutlass_effects::SELECTION.to_owned(),
        fields: half.to_fields(),
    };
    own_work(&mut picked, 0, object);
    for (name, draft) in [("mask", masked), ("cut-out", picked)] {
        let before = draft.clone();
        let hand = cropped_by_hand(&draft, &temp.0, &[at]);
        assert_ne!(
            draw(&draft, &temp.0, at),
            draw(&plain, &temp.0, at),
            "the {name} cuts something"
        );
        assert_eq!(
            draw(&draft, &temp.0, at),
            draw(&hand, &temp.0, at),
            "{name} on the CPU"
        );
        assert_eq!(
            gpu(&draft, &temp.0, at),
            gpu(&hand, &temp.0, at),
            "{name} on the GPU"
        );
        assert_eq!(draft, before);
    }
}

#[test]
fn the_other_side_of_a_transition_keeps_its_mask_on_its_own_window() {
    let (temp, mut draft) = project(Some("9:16"));
    keep_track(&temp, &draft, 0.95);
    let mut second = Segment::new("w", "m", TimeRange::new(3_000_000, 1_000_000));
    second.source_range = Some(TimeRange::new(3_000_000, 1_000_000));
    draft.tracks[0].segments.push(second);
    draft
        .materials
        .transitions
        .push(cutlass_model::MaterialTransition {
            id: "mix".into(),
            effect_id: "cutlass-dissolve".into(),
            duration: Micros(400_000),
            is_overlap: true,
            ..cutlass_model::MaterialTransition::default()
        });
    draft.tracks[0].segments[0]
        .extra_material_refs
        .push("mix".into());
    circled(&mut draft, 0);
    circled(&mut draft, 1);
    let at = 2_900_000;
    let hand = cropped_by_hand(&draft, &temp.0, &[at, 3_000_000]);
    let drawn = gpu(&draft, &temp.0, at);
    assert!(
        matches!(drawn.layers[0].source, crate::GpuSource::Transition { .. }),
        "{drawn:?}"
    );
    assert_eq!(drawn, gpu(&hand, &temp.0, at));
}

#[test]
fn a_host_reads_a_reframed_clips_frame_as_it_is_drawn() {
    let (temp, draft) = project(Some("9:16"));
    let at = Micros(2_500_000);
    let mut cut = CutDraft::default();
    let clip = SegmentId::new("v");
    let frame = |draft: &Draft| {
        let segment = &draft.tracks[0].segments[0];
        crate::clip_frame(draft, segment, at, (16, 16))
    };
    assert_eq!(cut.at(&draft, 0, Some(&temp.0), &clip, at), &draft);
    keep_track(&temp, &draft, 0.95);
    let hand = cropped_by_hand(&draft, &temp.0, &[at.0]);
    let seen = cut.at(&draft, 0, Some(&temp.0), &clip, at);
    assert_eq!(frame(seen), frame(&hand));
    assert_ne!(frame(seen), frame(&draft));
    let own = &seen.tracks[0].segments[0];
    assert_eq!(
        crate::whole_frame_point(seen, own, (1.0, 0.0)),
        crate::whole_frame_point(&hand, &hand.tracks[0].segments[0], (1.0, 0.0))
    );
    assert_eq!(cut.at(&draft, 0, None, &clip, at), &draft);
}

#[test]
fn a_reframed_clip_with_no_track_is_missing_its_subject() {
    let (temp, draft) = project(Some("9:16"));
    let on = TimeRange::new(2_000_000, 1);
    let ranges = [None, Some(&on)];
    for range in ranges {
        let missing = missing_subjects(&draft, &temp.0, range);
        assert_eq!(missing.len(), 1);
        assert_eq!(missing[0].segment_id, SegmentId::new("v"));
    }
    let off = TimeRange::new(0, 1);
    assert!(missing_subjects(&draft, &temp.0, Some(&off)).is_empty());
    let mut photo = draft.clone();
    photo.materials.videos[0].kind = "photo".into();
    assert!(missing_subjects(&photo, &temp.0, None).is_empty());
    assert!(missing_subjects(&project(None).1, &temp.0, None).is_empty());
    keep_track(&temp, &draft, 0.5);
    for range in ranges {
        assert!(missing_subjects(&draft, &temp.0, range).is_empty());
    }
}
