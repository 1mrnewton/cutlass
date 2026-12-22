use std::fs::{self, File};
use std::sync::atomic::{AtomicU64, Ordering};

use cutlass_container::{Demux, Input, OpenError, Probe, ProbeResult};
use cutlass_effects::{Pick, PickClick, REMOVAL};
use cutlass_engine::ReaderFactory;
use cutlass_model::{MaterialVideo, RawMaterial, Segment};
use cutlass_renderer_software::SoftwareDevice;
use cutlass_still::{StillDemux, StillProbe, still_limits};
use cutlass_store::removed_file;

use super::*;
use crate::nested::grouped;
use crate::{OpenClips, Snapshot, frame_in};

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "cutlass-eval-removal-{}-{}",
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

fn picked() -> Removal {
    Removal {
        picks: vec![Pick {
            frame: Micros(1_000_000),
            clicks: vec![PickClick {
                x: 0.5,
                y: 0.5,
                keep: true,
            }],
            brushes: Vec::new(),
        }],
        grow: 0.3,
    }
}

/// A project holding `pattern.png` as `walk.png`, and a draft whose one
/// clip shows a second of it from 1 s on a 16 by 16 canvas, with
/// `removal` when given.
fn project(removal: Option<Removal>) -> (Temp, Draft) {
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
        ..MaterialVideo::default()
    });
    let mut segment = Segment::new("v", "m", TimeRange::new(0, 1_000_000));
    segment.source_range = Some(TimeRange::new(1_000_000, 1_000_000));
    if let Some(removal) = removal {
        draft.materials.common_mask.push(RawMaterial {
            id: "r".into(),
            kind: REMOVAL.into(),
            fields: removal.to_fields(),
        });
        segment.extra_material_refs.push("r".into());
    }
    draft.tracks[0].segments.push(segment);
    (temp, draft)
}

#[test]
fn the_ask_is_the_stretch_the_clip_shows_with_its_removal() {
    let (temp, draft) = project(Some(picked()));
    let ask = removal_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    assert_eq!(ask.source, temp.0.join("walk.png").canonicalize().unwrap());
    assert_eq!(ask.range, TimeRange::new(1_000_000, 1_000_000));
    assert_eq!(ask.removal, picked());
    let key = ask.key();
    assert_eq!(key.method, REMOVE_METHOD);
    assert_eq!(key.removal, picked().key());
    // The hole is followed as Custom removal follows its picks.
    let hole = ask.hole();
    assert_eq!(hole.matting.mode, MattingMode::Custom);
    assert_eq!(hole.matting.picks, picked().picks);
    assert!(!hole.still);
}

#[test]
fn no_removal_or_no_pick_is_refused_and_a_photo_is_filled_as_one_picture() {
    let (temp, draft) = project(None);
    let root = Some(temp.0.as_path());
    assert!(removal_ask(&draft, root, &"v".into()).is_err());
    let (temp, draft) = project(Some(Removal::default()));
    let root = Some(temp.0.as_path());
    let Err(EnhanceError::Clip { reason }) = removal_ask(&draft, root, &"v".into()) else {
        panic!("an empty removal was asked for");
    };
    assert!(reason.contains("nothing picked"), "{reason}");
    let mut photo = draft;
    photo.materials.videos[0].kind = "photo".into();
    let ask = removal_ask_with(&photo, root, &"v".into(), picked()).unwrap();
    assert!(ask.still && ask.hole().still);
    assert_eq!(ask.range.start, Micros(0));
}

#[test]
fn a_clip_draws_from_its_filled_video_once_there_is_one() {
    let (temp, draft) = project(Some(picked()));
    let draw = |draft: &Draft| {
        let mut clips = OpenClips::new();
        frame_in(
            &Snapshot::new(draft),
            Micros(500_000),
            &mut SoftwareDevice::new(),
            &stills(),
            &mut clips,
            0,
            Some(&temp.0),
        )
        .unwrap()
        .rgba
    };
    let own = draw(&draft);
    assert_eq!(removed_copy(&draft, Some(&temp.0), &"v".into()), None);
    // The job's video: here the same pattern as a JPEG, which decodes to
    // other pixels, holding 0.5 s to 3 s of the file.
    let ask = removal_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    let file = removed_file(&temp.0, &ask.key(), &TimeRange::new(500_000, 2_500_000)).unwrap();
    fs::copy(fixture("pattern.jpg"), &file).unwrap();
    assert_eq!(
        removed_copy(&draft, Some(&temp.0), &"v".into()),
        Some((file, Micros(500_000)))
    );
    let filled = draw(&draft);
    assert_ne!(filled, own);
    // Other picks or another grow, or no project folder, draw its own file.
    let mut grown = picked();
    grown.grow = 0.9;
    let (_, other) = project(Some(grown));
    assert_eq!(draw(&other), own);
    assert_eq!(removed_copy(&draft, None, &"v".into()), None);
}

#[test]
fn a_photo_draws_from_its_filled_picture_all_through_the_clip() {
    let (temp, mut draft) = project(Some(picked()));
    draft.materials.videos[0].kind = "photo".into();
    let draw = |draft: &Draft, at: i64| {
        let mut clips = OpenClips::new();
        frame_in(
            &Snapshot::new(draft),
            Micros(at),
            &mut SoftwareDevice::new(),
            &stills(),
            &mut clips,
            0,
            Some(&temp.0),
        )
        .unwrap()
        .rgba
    };
    let own = draw(&draft, 500_000);
    let ask = removal_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    assert!(ask.still);
    let file = removed_file(&temp.0, &ask.key(), &ask.range).unwrap();
    fs::copy(fixture("pattern.jpg"), &file).unwrap();
    for at in [0, 500_000, 900_000] {
        let filled = draw(&draft, at);
        assert_ne!(filled, own, "at {at}");
        assert!(filled.iter().any(|v| *v != 0), "black at {at}");
    }
}

#[test]
fn a_filled_video_missing_inside_groups_is_found_and_once_made_draws_there() {
    let (temp, mut inner) = project(Some(picked()));
    inner.tracks[0].segments[0].target.start = Micros(2_000_000);
    let root = temp.0.as_path();
    let ask = removal_ask(&inner, Some(root), &"v".into()).unwrap();
    let draft = grouped(grouped(inner, "one"), "two");
    let missing = missing_removed(&draft, root, None);
    assert_eq!(missing.len(), 1);
    assert_eq!(
        (missing[0].segment_id.as_str(), &missing[0].ask),
        ("v", &ask)
    );
    let draw = |draft: &Draft| {
        let mut clips = OpenClips::new();
        frame_in(
            &Snapshot::new(draft),
            Micros(2_500_000),
            &mut SoftwareDevice::new(),
            &stills(),
            &mut clips,
            0,
            Some(root),
        )
        .unwrap()
        .rgba
    };
    let own = draw(&draft);
    let file = removed_file(root, &ask.key(), &ask.range).unwrap();
    fs::copy(fixture("pattern.jpg"), &file).unwrap();
    assert!(missing_removed(&draft, root, None).is_empty());
    assert_ne!(draw(&draft), own);
}
