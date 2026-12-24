use std::fs::{self, File};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cutlass_container::{Demux, Input, OpenError, Probe, ProbeResult};
use cutlass_effects::{MATTING, Pick, PickClick, Stroke, StrokeStyle};
use cutlass_engine::ReaderFactory;
use cutlass_model::{MaterialVideo, RawMaterial, Segment, TrackType};
use cutlass_renderer_software::SoftwareDevice;
use cutlass_still::{StillDemux, StillProbe, still_limits};
use cutlass_store::matte_file;

use super::*;
use crate::nested::grouped;
use crate::{OpenClips, Snapshot, frame_in};

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "cutlass-eval-matte-{}-{}",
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
    factory
}

/// A grey PNG, `width` by `height`, one byte a pixel row by row, stored
/// without compression.
fn grey_png(width: u32, height: u32, grey: &[u8]) -> Vec<u8> {
    fn crc(bytes: &[u8]) -> u32 {
        let mut crc = 0xffff_ffff_u32;
        for byte in bytes {
            crc ^= u32::from(*byte);
            for _ in 0..8 {
                crc = if crc & 1 == 1 {
                    (crc >> 1) ^ 0xedb8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }
    fn chunk(out: &mut Vec<u8>, kind: &[u8], data: &[u8]) {
        out.extend_from_slice(&u32::try_from(data.len()).unwrap().to_be_bytes());
        let mut body = kind.to_vec();
        body.extend_from_slice(data);
        out.extend_from_slice(&body);
        out.extend_from_slice(&crc(&body).to_be_bytes());
    }
    let mut raw = Vec::new();
    for row in grey.chunks(width as usize) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let (mut a, mut b) = (1_u32, 0_u32);
    for byte in &raw {
        a = (a + u32::from(*byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    let mut zlib = vec![0x78, 0x01, 1];
    let len = u16::try_from(raw.len()).unwrap();
    zlib.extend_from_slice(&len.to_le_bytes());
    zlib.extend_from_slice(&(!len).to_le_bytes());
    zlib.extend_from_slice(&raw);
    zlib.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut header = Vec::new();
    header.extend_from_slice(&width.to_be_bytes());
    header.extend_from_slice(&height.to_be_bytes());
    header.extend_from_slice(&[8, 0, 0, 0, 0]);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    chunk(&mut out, b"IHDR", &header);
    chunk(&mut out, b"IDAT", &zlib);
    chunk(&mut out, b"IEND", &[]);
    out
}

/// A project holding `pattern.png` as `walk.png`, and a draft whose one
/// clip shows a second of it from 1 s on a 16 by 16 canvas, with
/// `matting` when there is some.
fn project(matting: Option<&Matting>) -> (Temp, Draft) {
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
    let mut segment = Segment::new("v", "m", TimeRange::new(2_000_000, 1_000_000));
    segment.source_range = Some(TimeRange::new(1_000_000, 1_000_000));
    if let Some(matting) = matting {
        draft.materials.common_mask.push(RawMaterial {
            id: "r".into(),
            kind: MATTING.into(),
            fields: matting.to_fields(),
        });
        segment.extra_material_refs.push("r".into());
    }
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

/// Writes the job's matte for `draft`'s clip: the right half kept, at
/// half the clip's size so it is stretched.
fn keep_matte(temp: &Temp, draft: &Draft) -> PathBuf {
    let ask = matte_ask(draft, Some(&temp.0), &"v".into()).unwrap();
    let file = matte_file(&temp.0, &ask.key(), &TimeRange::new(500_000, 2_500_000)).unwrap();
    let grey: Vec<u8> = (0..8 * 8)
        .map(|i| if i % 8 >= 4 { 255 } else { 0 })
        .collect();
    fs::write(&file, grey_png(8, 8, &grey)).unwrap();
    file
}

fn alpha_at(rgba: &[u8], x: usize, y: usize) -> u8 {
    rgba[(y * 16 + x) * 4 + 3]
}

#[test]
fn the_ask_names_the_model_and_the_picks() {
    let (temp, draft) = project(Some(&Matting::auto()));
    let ask = matte_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    assert_eq!(ask.source, temp.0.join("walk.png").canonicalize().unwrap());
    assert_eq!(ask.range, TimeRange::new(1_000_000, 1_000_000));
    assert_eq!(ask.rate, 10.0);
    let key = ask.key();
    assert_eq!(
        (key.model.as_str(), key.picks.as_str()),
        (MATTE_AUTO_MODEL, "")
    );
    assert_eq!(ask.frames().range, ask.range);

    let custom = Matting {
        mode: MattingMode::Custom,
        picks: vec![Pick {
            frame: Micros(1_200_000),
            clicks: vec![PickClick {
                x: 0.5,
                y: 0.5,
                keep: true,
            }],
            brushes: Vec::new(),
        }],
        ..Matting::auto()
    };
    let (temp, draft) = project(Some(&custom));
    let key = matte_ask(&draft, Some(&temp.0), &"v".into()).unwrap().key();
    assert_eq!(key.model, MATTE_FOLLOW_MODEL);
    assert_eq!(key.picks, custom.picks_key());
}

#[test]
fn no_matting_no_pick_a_graphic_or_a_file_outside_is_refused() {
    let (temp, plain) = project(None);
    let root = Some(temp.0.as_path());
    assert!(matte_ask(&plain, root, &"v".into()).is_err());
    let unpicked = Matting {
        mode: MattingMode::Custom,
        ..Matting::auto()
    };
    let (temp, draft) = project(Some(&unpicked));
    let root = Some(temp.0.as_path());
    let Err(EnhanceError::Clip { reason }) = matte_ask(&draft, root, &"v".into()) else {
        panic!("a Custom removal with no pick was asked for");
    };
    assert!(reason.contains("picked"), "{reason}");
    let (temp, draft) = project(Some(&Matting::auto()));
    let root = Some(temp.0.as_path());
    let mut text = draft.clone();
    text.tracks[0].kind = TrackType::Text;
    assert!(matte_ask(&text, root, &"v".into()).is_err());
    let mut escaping = draft;
    escaping.materials.videos[0].path = "../../etc/passwd".into();
    assert!(matte_ask(&escaping, root, &"v".into()).is_err());
}

#[test]
fn a_cut_out_clip_draws_uncut_until_its_matte_is_made_then_cut() {
    let (temp, draft) = project(Some(&Matting::auto()));
    let (_, plain) = project(None);
    let own = draw(&plain, &temp.0, 2_500_000);
    assert_eq!(draw(&draft, &temp.0, 2_500_000), own, "no matte yet: uncut");
    assert_eq!(matte_video(&draft, Some(&temp.0), &"v".into()), None);

    let file = keep_matte(&temp, &draft);
    assert_eq!(
        matte_video(&draft, Some(&temp.0), &"v".into()),
        Some((file, Micros(500_000)))
    );
    let cut = draw(&draft, &temp.0, 2_500_000);
    for y in [0, 8, 15] {
        assert_eq!(alpha_at(&cut, 1, y), 0, "the left half is removed");
        assert_eq!(alpha_at(&cut, 14, y), alpha_at(&own, 14, y));
        assert_eq!(
            &cut[(y * 16 + 14) * 4..(y * 16 + 15) * 4],
            &own[(y * 16 + 14) * 4..(y * 16 + 15) * 4],
            "the right half is the clip"
        );
    }
    // No project folder, or the clip's file changed: drawn uncut.
    assert_eq!(matte_video(&draft, None, &"v".into()), None);
    // A matte made by other picks is not this clip's.
    let other = Matting {
        mode: MattingMode::Custom,
        picks: vec![Pick {
            frame: Micros(1_000_000),
            clicks: vec![PickClick {
                x: 0.1,
                y: 0.1,
                keep: true,
            }],
            brushes: Vec::new(),
        }],
        ..Matting::auto()
    };
    let (_, picked) = project(Some(&other));
    assert_eq!(draw(&picked, &temp.0, 2_500_000), own);
}

#[test]
fn an_outline_is_drawn_under_the_kept_half() {
    let outlined = Matting {
        stroke: Some(Stroke {
            size: 1.0,
            ..Stroke::new(StrokeStyle::Solid)
        }),
        ..Matting::auto()
    };
    let (temp, draft) = project(Some(&outlined));
    keep_matte(&temp, &draft);
    let drawn = draw(&draft, &temp.0, 2_500_000);
    // The matte's soft edge is at x 7 and 8 once stretched. The band sits
    // under it and a pixel past it, and leaves the far left removed.
    assert_eq!(alpha_at(&drawn, 7, 8), 255);
    assert_eq!(alpha_at(&drawn, 8, 8), 255);
    assert_eq!(alpha_at(&drawn, 5, 8), 0);
    assert_eq!(alpha_at(&drawn, 1, 8), 0);
    // Solid's colour is #ffd23f: its red shows at full under the edge.
    assert!(
        drawn[(8 * 16 + 7) * 4] >= 191,
        "{}",
        drawn[(8 * 16 + 7) * 4]
    );
}

#[test]
fn cut_out_stretches_the_matte_and_feathers_it() {
    let picture = CpuBytes::new(8, 1, vec![255; 8 * 4]).unwrap();
    let mut matte_rgba = Vec::new();
    for value in [0_u8, 0, 255, 255] {
        matte_rgba.extend_from_slice(&[value, value, value, 255]);
    }
    let matte = CpuBytes::new(4, 1, matte_rgba).unwrap();
    let cut = cut_out(picture.clone(), &matte, &Matting::auto());
    let alpha: Vec<u8> = cut.rgba().chunks(4).map(|px| px[3]).collect();
    assert_eq!(alpha[0], 0);
    assert_eq!(alpha[7], 255);
    assert!(alpha.windows(2).all(|pair| pair[0] <= pair[1]));
    // A matte of no size leaves the picture uncut.
    let empty = CpuBytes::new(0, 0, Vec::new()).unwrap();
    assert_eq!(cut_out(picture.clone(), &empty, &Matting::auto()), picture);
}

#[test]
fn a_photo_is_cut_by_one_matte_picture_wherever_it_is_trimmed() {
    let (temp, mut draft) = project(Some(&Matting::auto()));
    draft.materials.videos[0].kind = "photo".into();
    let ask = matte_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    assert!(ask.still);
    assert_eq!(ask.range, TimeRange::new(0, 100_000), "its first frame");
    let file = matte_file(&temp.0, &ask.key(), &ask.range).unwrap();
    let grey: Vec<u8> = (0..8 * 8)
        .map(|i| if i % 8 >= 4 { 255 } else { 0 })
        .collect();
    fs::write(&file, grey_png(8, 8, &grey)).unwrap();

    let (_, mut plain) = project(None);
    plain.materials.videos[0].kind = "photo".into();
    let own = draw(&plain, &temp.0, 2_500_000);
    for at in [2_000_000, 2_900_000] {
        let cut = draw(&draft, &temp.0, at);
        assert_eq!(alpha_at(&cut, 1, 8), 0, "at {at}: the left half is removed");
        assert_eq!(alpha_at(&cut, 14, 8), alpha_at(&own, 14, 8));
    }
    // Trimmed to show another stretch, it needs no new matte.
    draft.tracks[0].segments[0].source_range = Some(TimeRange::new(3_000_000, 1_500_000));
    draft.tracks[0].segments[0].target = TimeRange::new(2_000_000, 1_500_000);
    assert_eq!(
        matte_ask(&draft, Some(&temp.0), &"v".into()).unwrap().key(),
        ask.key()
    );
    assert_eq!(
        matte_video(&draft, Some(&temp.0), &"v".into()).map(|(path, _)| path),
        Some(file)
    );
    let cut = draw(&draft, &temp.0, 3_200_000);
    assert_eq!(alpha_at(&cut, 1, 8), 0, "trimmed, it is still cut");
}

/// `draft` with `effect` on an effect row bound to its clip.
fn bound(mut draft: Draft, effect: &str) -> Draft {
    draft
        .materials
        .video_effects
        .push(cutlass_model::MaterialVideoEffect {
            id: "fx".into(),
            effect_id: effect.to_owned(),
            ..cutlass_model::MaterialVideoEffect::default()
        });
    let mut row = cutlass_model::Track::main("effects");
    row.kind = TrackType::Effect;
    let mut mark = Segment::new("fx", "fx", TimeRange::new(2_000_000, 1_000_000));
    mark.bind_to(Some(&"v".into()));
    row.segments.push(mark);
    draft.tracks.push(row);
    draft
}

#[test]
fn only_a_bound_body_effect_asks_for_the_subject() {
    let (temp, plain) = project(None);
    let root = Some(temp.0.as_path());
    let clip = plain.tracks[0].segments[0].clone();
    assert!(subject_matting(&plain, &clip).is_none());
    assert!(subject_ask(&plain, root, &"v".into()).is_err());
    // A plain effect bound to the clip does not read a subject.
    let graded = bound(plain.clone(), "recipe/film-grain");
    assert!(!crate::effect::body_bound(&graded, &"v".into()));
    assert!(subject_ask(&graded, root, &"v".into()).is_err());
    // A body effect does, and asks for the matte Remove BG's Auto would.
    let lit = bound(plain, "recipe/neon-outline");
    assert!(crate::effect::body_bound(&lit, &"v".into()));
    let ask = subject_ask(&lit, root, &"v".into()).unwrap();
    let (temp, auto) = project(Some(&Matting::auto()));
    let removed = matte_ask(&auto, Some(&temp.0), &"v".into()).unwrap();
    assert_eq!(ask.key().model, removed.key().model);
    assert_eq!(ask.key().picks, removed.key().picks);
    assert_eq!(ask.range, removed.range);
    // Hidden, it asks for nothing.
    let mut hidden = lit;
    hidden.tracks[1].segments[0].visible = false;
    assert!(subject_ask(&hidden, root, &"v".into()).is_err());
}

#[test]
fn a_removed_clip_finds_its_subject_with_its_own_picks_and_no_outline() {
    let custom = Matting {
        mode: MattingMode::Custom,
        picks: vec![Pick {
            frame: Micros(1_200_000),
            clicks: vec![PickClick {
                x: 0.5,
                y: 0.5,
                keep: true,
            }],
            brushes: Vec::new(),
        }],
        stroke: Some(Stroke::new(StrokeStyle::Solid)),
        ..Matting::auto()
    };
    let (temp, draft) = project(Some(&custom));
    let draft = bound(draft, "recipe/golden-aura");
    let clip = draft.tracks[0].segments[0].clone();
    let matting = subject_matting(&draft, &clip).unwrap();
    assert!(matting.stroke.is_none());
    assert_eq!(matting.picks, custom.picks);
    let ask = subject_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    assert_eq!(ask.key().model, MATTE_FOLLOW_MODEL);
    assert_eq!(ask.key().picks, custom.picks_key());
}

#[test]
fn a_body_effect_leaves_its_clip_uncut_and_finds_the_subject_once_made() {
    let (temp, plain) = project(None);
    let draft = bound(plain.clone(), "recipe/neon-outline");
    assert!(subject_video(&draft, Some(&temp.0), &"v".into()).is_none());
    let ask = subject_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    let file = matte_file(&temp.0, &ask.key(), &TimeRange::new(500_000, 2_500_000)).unwrap();
    fs::write(&file, grey_png(8, 8, &[255; 64])).unwrap();
    let (path, _) = subject_video(&draft, Some(&temp.0), &"v".into()).unwrap();
    assert_eq!(path, file);
    // The subject matte does not cut the clip: the CPU frame drops the
    // recipe and draws the clip whole, as with no effect.
    let left = draw(&draft, &temp.0, 2_500_000);
    assert_eq!(alpha_at(&left, 1, 8), 255);
    assert_eq!(left, draw(&plain, &temp.0, 2_500_000));
}

/// `layers`, one line a layer, nested ones indented.
fn shape(layers: &[GpuLayer], depth: usize, out: &mut Vec<String>) {
    for layer in layers {
        let pad = "  ".repeat(depth);
        match &layer.source {
            GpuSource::BodyEffect { subject, .. } => {
                out.push(format!("{pad}body"));
                shape(&subject.layers, depth + 1, out);
            }
            GpuSource::Nested(child) => {
                out.push(format!("{pad}nested"));
                shape(&child.layers, depth + 1, out);
            }
            GpuSource::Effect(..) => out.push(format!("{pad}effect")),
            GpuSource::Yuv { .. } => out.push(format!("{pad}yuv")),
            GpuSource::Rgba(_) => out.push(format!("{pad}rgba")),
            GpuSource::Select(_) => out.push(format!("{pad}select")),
            GpuSource::Erase(child) => {
                out.push(format!("{pad}erase"));
                shape(&child.layers, depth + 1, out);
            }
            _ => out.push(format!("{pad}other")),
        }
    }
}

/// `draft`'s GPU layers at `at`, as [`shape`] lists them.
fn gpu_shape(draft: &Draft, root: &Path, at: i64) -> Vec<String> {
    let layers = crate::layers_in(
        &Snapshot::new(draft),
        Micros(at),
        &mut SoftwareDevice::new(),
        &stills(),
        &mut OpenClips::new(),
        0,
        Some(root),
    )
    .unwrap();
    let mut out = Vec::new();
    shape(&layers.layers, 0, &mut out);
    out
}

/// `draft` with `effect` on a lane of its own over its clip's time, the
/// top row.
fn free(mut draft: Draft, effect: &str) -> Draft {
    draft = bound(draft, effect);
    let row = draft.tracks.pop().expect("the effect row");
    draft.tracks.insert(0, row);
    let mark = &mut draft.tracks[0].segments[0];
    mark.bind_to(None);
    mark.render_index = TrackType::Effect.render_floor().unwrap_or(0);
    draft
}

#[test]
fn a_body_effect_on_its_own_lane_lights_the_clips_under_it() {
    let (temp, plain) = project(None);
    let draft = free(plain.clone(), "recipe/neon-outline");
    // It wants the clip's subject though it is bound to nothing.
    assert!(crate::effect::body_bound(&draft, &"v".into()));
    // Until the matte is made it is a plain effect, which leaves the
    // picture as it is.
    assert_eq!(gpu_shape(&draft, &temp.0, 2_500_000), ["rgba", "effect"]);
    let ask = subject_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    let file = matte_file(&temp.0, &ask.key(), &TimeRange::new(500_000, 2_500_000)).unwrap();
    fs::write(&file, grey_png(8, 8, &[255; 64])).unwrap();
    // Then it reads the clip's subject on a canvas of its own: the photo
    // cut down to its matte, then its frame marked faintly.
    assert_eq!(
        gpu_shape(&draft, &temp.0, 2_500_000),
        ["rgba", "body", "  nested", "    rgba", "    rgba"]
    );
    // Over another time it wants no subject.
    let mut later = free(plain, "recipe/neon-outline");
    later.tracks[0].segments[0].target = TimeRange::new(4_000_000, 1_000_000);
    assert!(!crate::effect::body_bound(&later, &"v".into()));
    // Nor drawn under the clip, where it cannot light it.
    let mut under = draft.clone();
    let row = under.tracks.remove(0);
    under.tracks.push(row);
    assert!(!crate::effect::body_bound(&under, &"v".into()));
}

#[test]
fn a_clip_over_the_people_hides_them_from_a_body_effect_on_its_own_lane() {
    let (temp, plain) = project(None);
    let mut draft = free(plain, "recipe/neon-outline");
    let ask = subject_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    let file = matte_file(&temp.0, &ask.key(), &TimeRange::new(500_000, 2_500_000)).unwrap();
    fs::write(&file, grey_png(8, 8, &[255; 64])).unwrap();
    // A colour clip on the row above the photo, under the effect.
    draft
        .materials
        .material_colors
        .push(cutlass_model::MaterialColorConfig {
            id: "grey".into(),
            is_color_clip: true,
            solid_color: "0xFF606060".to_owned(),
            ..cutlass_model::MaterialColorConfig::default()
        });
    let mut row = cutlass_model::Track::main("over");
    row.segments.push(Segment::new(
        "cover",
        "grey",
        TimeRange::new(2_000_000, 1_000_000),
    ));
    draft.tracks.insert(1, row);
    let shape = gpu_shape(&draft, &temp.0, 2_500_000);
    // The photo's subject, then what the colour clip covers taken away.
    let body = shape
        .iter()
        .position(|line| line == "body")
        .expect("in the shape");
    let erase = shape
        .iter()
        .position(|line| line == "  erase")
        .expect("in the shape");
    assert!(body < erase, "{shape:?}");
    let nested = shape
        .iter()
        .position(|line| line == "  nested")
        .expect("in the shape");
    assert!(nested < erase, "{shape:?}");
    // With no clip over it, nothing is taken away.
    draft.tracks.remove(0);
    assert!(
        !gpu_shape(&draft, &temp.0, 2_500_000)
            .iter()
            .any(|line| line.contains("erase"))
    );
}

#[test]
fn a_body_effect_bound_to_a_photo_reads_its_subject() {
    let (temp, plain) = project(None);
    let draft = bound(plain, "recipe/neon-outline");
    let ask = subject_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    let file = matte_file(&temp.0, &ask.key(), &TimeRange::new(500_000, 2_500_000)).unwrap();
    fs::write(&file, grey_png(8, 8, &[255; 64])).unwrap();
    let shape = gpu_shape(&draft, &temp.0, 2_500_000);
    assert!(shape.contains(&"  body".to_owned()), "{shape:?}");
}

/// A finder that says every pixel is a person, or none is, and counts the
/// frames it reads.
struct Finder {
    person: Option<u8>,
    ready: bool,
    read: std::sync::Mutex<Vec<(u32, u32)>>,
}

impl crate::SubjectFinder for Finder {
    fn find(&self, width: u32, height: u32, rgb: &[u8]) -> Option<Vec<u8>> {
        assert_eq!(rgb.len(), width as usize * height as usize * 3);
        self.read.lock().unwrap().push((width, height));
        self.person
            .map(|v| vec![v; width as usize * height as usize])
    }

    fn ready(&self) -> bool {
        self.ready
    }
}

/// `draft`'s GPU layers at each of `times` drawn with `finder`, as
/// [`shape`] lists them.
fn live_shapes(
    draft: &Draft,
    root: &Path,
    times: &[i64],
    finder: &Arc<Finder>,
) -> Vec<Vec<String>> {
    let mut clips = OpenClips::new();
    clips.set_subject_finder(Some(finder.clone()));
    times
        .iter()
        .map(|&at| {
            let layers = crate::layers_in(
                &Snapshot::new(draft),
                Micros(at),
                &mut SoftwareDevice::new(),
                &stills(),
                &mut clips,
                0,
                Some(root),
            )
            .unwrap();
            let mut out = Vec::new();
            shape(&layers.layers, 0, &mut out);
            out
        })
        .collect()
}

#[test]
fn a_finder_lights_a_body_effect_with_no_matte_made_reading_each_picture_once() {
    let (temp, plain) = project(None);
    let draft = free(plain, "recipe/neon-outline");
    assert!(subject_video(&draft, Some(&temp.0), &"v".into()).is_none());
    let finder = Arc::new(Finder {
        person: Some(255),
        ready: true,
        read: std::sync::Mutex::new(Vec::new()),
    });
    // Two draws of the one photo picture: it is read once, at its size.
    let shapes = live_shapes(&draft, &temp.0, &[2_500_000, 2_600_000], &finder);
    for shape in &shapes {
        assert_eq!(shape, &["rgba", "body", "  nested", "    rgba", "    rgba"]);
    }
    assert_eq!(*finder.read.lock().unwrap(), [(16, 16)]);
    // A finder that cannot tell leaves the effect plain, as with no matte.
    let blind = Arc::new(Finder {
        person: None,
        ready: true,
        read: std::sync::Mutex::new(Vec::new()),
    });
    let shapes = live_shapes(&draft, &temp.0, &[2_500_000], &blind);
    assert_eq!(shapes[0], ["rgba", "effect"]);
    // A clip with Remove BG of its own still reads its own matte.
    let (temp, removed) = project(Some(&Matting::auto()));
    let draft = free(removed, "recipe/neon-outline");
    keep_matte(&temp, &draft);
    let shapes = live_shapes(&draft, &temp.0, &[2_500_000], &finder);
    assert!(shapes[0].contains(&"body".to_owned()), "{:?}", shapes[0]);
    assert_eq!(
        finder.read.lock().unwrap().len(),
        1,
        "its own matte, not the finder"
    );
}

#[test]
fn the_preview_draws_on_while_the_finder_loads_and_export_waits_for_it() {
    let (temp, plain) = project(None);
    let draft = free(plain, "recipe/neon-outline");
    let loading = Arc::new(Finder {
        person: Some(255),
        ready: false,
        read: std::sync::Mutex::new(Vec::new()),
    });
    let draw = |clips: &mut OpenClips| {
        let layers = crate::layers_in(
            &Snapshot::new(&draft),
            Micros(2_500_000),
            &mut SoftwareDevice::new(),
            &stills(),
            clips,
            0,
            Some(&temp.0),
        )
        .unwrap();
        let mut out = Vec::new();
        shape(&layers.layers, 0, &mut out);
        out
    };
    let mut clips = OpenClips::new();
    clips.set_subject_finder(Some(loading.clone()));
    clips.set_patient(false);
    // The preview draws the effect plain, asks to be drawn again, and has
    // not waited on the finder.
    assert_eq!(draw(&mut clips), ["rgba", "effect"]);
    assert!(clips.take_stale());
    assert!(!clips.take_stale());
    assert!(loading.read.lock().unwrap().is_empty());
    // Export asks the finder, which waits for its model.
    clips.set_patient(true);
    assert_eq!(
        draw(&mut clips),
        ["rgba", "body", "  nested", "    rgba", "    rgba"]
    );
    assert_eq!(loading.read.lock().unwrap().len(), 1);
}

#[test]
fn a_phone_portrait_matte_cuts_until_the_auto_model_makes_its_own() {
    let (temp, draft) = project(Some(&Matting::auto()));
    let ask = matte_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    assert!(made_matte(&temp.0, &ask).is_none());
    let portrait = ask.key_by(MATTE_PORTRAIT_MODEL);
    assert_ne!(portrait, ask.key());
    let file = matte_file(&temp.0, &portrait, &ask.range).unwrap();
    fs::write(&file, grey_png(16, 16, &[255; 256])).unwrap();
    assert_eq!(made_matte(&temp.0, &ask).unwrap().0, file);
    // The Auto removal model's own matte comes first once it is made.
    let own = matte_file(&temp.0, &ask.key(), &ask.range).unwrap();
    fs::write(&own, grey_png(16, 16, &[255; 256])).unwrap();
    assert_eq!(made_matte(&temp.0, &ask).unwrap().0, own);
}

#[test]
fn a_person_finder_matte_cuts_ahead_of_an_old_portrait_one() {
    let (temp, draft) = project(Some(&Matting::auto()));
    let ask = matte_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    let portrait = matte_file(&temp.0, &ask.key_by(MATTE_PORTRAIT_MODEL), &ask.range).unwrap();
    fs::write(&portrait, grey_png(16, 16, &[255; 256])).unwrap();
    let people = matte_file(&temp.0, &ask.key_by(MATTE_PEOPLE_MODEL), &ask.range).unwrap();
    fs::write(&people, grey_png(16, 16, &[255; 256])).unwrap();
    assert_eq!(made_matte(&temp.0, &ask).unwrap().0, people);
    // Custom removal never takes an Auto removal matte.
    let custom = MatteAsk {
        matting: Matting {
            mode: MattingMode::Custom,
            ..Matting::auto()
        },
        ..ask
    };
    assert!(made_matte(&temp.0, &custom).is_none());
}

#[test]
fn a_matte_missing_inside_groups_is_found_and_once_made_cuts_the_clip_there() {
    let (temp, inner) = project(Some(&Matting::auto()));
    let root = temp.0.as_path();
    let ask = matte_ask(&inner, Some(root), &"v".into()).unwrap();
    let draft = grouped(grouped(inner.clone(), "one"), "two");
    let missing = missing_mattes(&draft, root, None);
    assert_eq!(
        missing,
        vec![MissingMatte {
            segment_id: "v".into(),
            ask,
            body: false,
        }]
    );
    // Only what a frame in the range shows is wanted there.
    assert_eq!(
        missing_mattes(&draft, root, Some(&TimeRange::new(2_000_000, 1))),
        missing
    );
    let before = TimeRange::new(0, 1_000_000);
    assert!(missing_mattes(&draft, root, Some(&before)).is_empty());
    let mut hidden = draft.clone();
    hidden.tracks[0].segments[0].visible = false;
    let whole = TimeRange::new(0, 5_000_000);
    assert!(missing_mattes(&hidden, root, Some(&whole)).is_empty());
    // A compound played twice still lacks one matte.
    let mut twice = draft.clone();
    let mut again = twice.tracks[0].segments[0].clone();
    again.id = "again".into();
    again.target = TimeRange::new(3_000_000, 1_000_000);
    twice.tracks[0].segments.push(again);
    assert_eq!(missing_mattes(&twice, root, None).len(), 1);

    let uncut = draw(&draft, root, 2_500_000);
    assert_eq!(alpha_at(&uncut, 1, 8), 255);
    keep_matte(&temp, &inner);
    assert!(missing_mattes(&draft, root, None).is_empty());
    let cut = draw(&draft, root, 2_500_000);
    assert_eq!((alpha_at(&cut, 1, 8), alpha_at(&cut, 14, 8)), (0, 255));
}

#[test]
fn a_body_effect_in_a_group_lacks_its_subject_until_it_is_made() {
    let (temp, plain) = project(None);
    let root = temp.0.as_path();
    assert!(missing_mattes(&grouped(plain.clone(), "one"), root, None).is_empty());
    let lit = bound(plain, "recipe/neon-outline");
    let draft = grouped(lit.clone(), "one");
    let missing = missing_mattes(&draft, root, None);
    assert_eq!(missing.len(), 1);
    assert!(missing[0].body);
    let file = matte_file(root, &missing[0].ask.key(), &missing[0].ask.range).unwrap();
    fs::write(&file, grey_png(8, 8, &[255; 64])).unwrap();
    assert!(missing_mattes(&draft, root, None).is_empty());
    // A clip whose file is gone has no matte to make.
    fs::remove_file(&file).unwrap();
    fs::remove_file(root.join("walk.png")).unwrap();
    assert!(missing_mattes(&draft, root, None).is_empty());
}

#[test]
fn looking_for_missing_mattes_does_not_go_through_the_draft_for_every_clip() {
    let (temp, plain) = project(None);
    // An effect that reads no subject, over two thousand clips.
    let mut draft = bound(plain, "recipe/film-grain");
    let clip = draft.tracks[0].segments[0].clone();
    draft.tracks[0].segments = (0..2_000)
        .map(|at| {
            let mut next = clip.clone();
            next.id = format!("v{at}").into();
            next.target = TimeRange::new(at * 100_000, 100_000);
            next
        })
        .collect();
    let best = |run: &dyn Fn() -> bool| {
        (0..3)
            .map(|_| {
                let start = std::time::Instant::now();
                assert!(run());
                start.elapsed()
            })
            .min()
            .unwrap()
    };
    let swept = best(&|| missing_mattes(&draft, &temp.0, None).is_empty());
    let each = best(&|| {
        let mut clips = draft.tracks[0].segments.iter();
        !clips.any(|clip| crate::effect::body_bound(&draft, &clip.id))
    });
    assert!(swept * 4 < each, "{swept:?} is not a quarter of {each:?}");
}

#[test]
fn every_clip_a_body_effect_lights_is_missing_its_matte_and_no_other() {
    let (temp, plain) = project(None);
    let mut draft = free(plain, "recipe/neon-outline");
    // The effect runs from 2 s to 3 s: over the first clip and the second,
    // and not the third.
    let clip = draft.tracks[1].segments[0].clone();
    draft.tracks[1].segments = [(0, 2_500_000), (2_500_000, 1_000_000), (3_500_000, 500_000)]
        .into_iter()
        .enumerate()
        .map(|(at, (start, duration))| {
            let mut next = clip.clone();
            next.id = format!("v{at}").into();
            next.target = TimeRange::new(start, duration);
            next.source_range = Some(TimeRange::new(start, duration));
            next
        })
        .collect();
    let missing: Vec<_> = missing_mattes(&draft, &temp.0, None)
        .into_iter()
        .map(|missing| (missing.segment_id, missing.body))
        .collect();
    assert_eq!(missing, [("v0".into(), true), ("v1".into(), true)]);
    for (id, lit) in [("v0", true), ("v1", true), ("v2", false)] {
        assert_eq!(crate::effect::body_bound(&draft, &id.into()), lit, "{id}");
    }
}

thread_local! {
    static OPENS: RefCell<Vec<PathBuf>> = const { RefCell::new(Vec::new()) };
}

/// [`stills`] that keeps the files this thread opens in [`OPENS`].
fn counted_stills() -> ReaderFactory {
    fn open(path: &Path) -> Result<Box<dyn Demux>, OpenError> {
        OPENS.with_borrow_mut(|opens| opens.push(path.to_path_buf()));
        open_still(path)
    }
    let mut factory = ReaderFactory::new();
    factory.register_container(
        |header: &[u8]| -> ProbeResult { StillProbe.probe(header) },
        open,
    );
    cutlass_png::register_decoders(factory.decoders_mut());
    factory
}

/// The files opened since the last time, each once.
fn opened_files() -> Vec<PathBuf> {
    let mut files = OPENS.take();
    files.sort();
    files.dedup();
    files
}

/// `draft` at 2.5 s as `clips` draw it at `revision`, and the files opened
/// for it.
fn drawn_at(
    clips: &mut OpenClips,
    readers: &ReaderFactory,
    draft: &Draft,
    root: &Path,
    revision: u64,
) -> (Vec<u8>, Vec<PathBuf>) {
    OPENS.take();
    let frame = frame_in(
        &Snapshot::new(draft),
        Micros(2_500_000),
        &mut SoftwareDevice::new(),
        readers,
        clips,
        revision,
        Some(root),
    )
    .unwrap();
    (frame.rgba, opened_files())
}

/// Each step of a held slider is a revision: the matte was opened, sought
/// and decoded again for every one, on the window's thread.
#[test]
fn a_matte_stays_open_from_one_revision_to_the_next_until_it_changes() {
    let (temp, mut draft) = project(Some(&Matting::auto()));
    let file = keep_matte(&temp, &draft);
    let (readers, mut clips) = (counted_stills(), OpenClips::new());
    let (first, opens) = drawn_at(&mut clips, &readers, &draft, &temp.0, 1);
    assert_eq!(opens.len(), 2, "the clip and its matte are opened");
    assert_eq!(alpha_at(&first, 1, 8), 0);
    for revision in 2..6 {
        draft.tracks[0].segments[0].clip.alpha = 1.0 - revision as f64 / 10.0;
        let (drawn, opens) = drawn_at(&mut clips, &readers, &draft, &temp.0, revision);
        assert!(opens.is_empty(), "revision {revision}: {opens:?}");
        assert_eq!(drawn, draw(&draft, &temp.0, 2_500_000));
    }
    // Made again where it lies: the new one cuts.
    fs::write(&file, grey_png(4, 4, &[0; 16])).unwrap();
    let (drawn, opens) = drawn_at(&mut clips, &readers, &draft, &temp.0, 6);
    assert_eq!(
        opens,
        std::slice::from_ref(&file),
        "only the matte is opened again"
    );
    assert!((0..16).all(|x| alpha_at(&drawn, x, 8) == 0));
    // A trim reads another part of both files.
    draft.tracks[0].segments[0].source_range = Some(TimeRange::new(1_200_000, 1_000_000));
    let (_, opens) = drawn_at(&mut clips, &readers, &draft, &temp.0, 7);
    assert_eq!(
        opens.len(),
        2,
        "the clip and its matte are read from elsewhere"
    );
    // Remove BG off for two revisions: nothing cuts, and the matte is let
    // go, so it is opened when the clip has it again.
    let refs = std::mem::take(&mut draft.tracks[0].segments[0].extra_material_refs);
    for revision in 8..10 {
        let (drawn, _) = drawn_at(&mut clips, &readers, &draft, &temp.0, revision);
        assert!((0..16).all(|x| alpha_at(&drawn, x, 8) > 0));
    }
    draft.tracks[0].segments[0].extra_material_refs = refs;
    let (_, opens) = drawn_at(&mut clips, &readers, &draft, &temp.0, 10);
    assert_eq!(opens, [file]);
}

#[test]
fn a_body_effects_matte_stays_open_from_one_revision_to_the_next() {
    let (temp, plain) = project(None);
    let mut draft = bound(plain, "recipe/neon-outline");
    let ask = subject_ask(&draft, Some(&temp.0), &"v".into()).unwrap();
    let file = matte_file(&temp.0, &ask.key(), &TimeRange::new(500_000, 2_500_000)).unwrap();
    fs::write(&file, grey_png(8, 8, &[255; 64])).unwrap();
    let (readers, mut clips) = (counted_stills(), OpenClips::new());
    let mut opened = Vec::new();
    for revision in 1..4 {
        draft.tracks[0].segments[0].clip.alpha = 1.0 - revision as f64 / 10.0;
        OPENS.take();
        crate::layers_in(
            &Snapshot::new(&draft),
            Micros(2_500_000),
            &mut SoftwareDevice::new(),
            &readers,
            &mut clips,
            revision,
            Some(&temp.0),
        )
        .unwrap();
        opened.push(opened_files().len());
    }
    assert_eq!(opened, [2, 0, 0], "the clip and its subject, once");
}
